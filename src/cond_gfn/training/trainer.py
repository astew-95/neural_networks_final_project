import copy
import time
import torch
from cond_gfn.data.examples import BatchStream, sample_spins_uniform
from cond_gfn.gfn.sampling import sample, score_trajectory
from cond_gfn.models.conditional_ffn import parameter_count
from cond_gfn.training.checkpoints import save_checkpoint
from cond_gfn.training.evaluation import evaluate, export_distribution, sampling_benchmark

def training_step(model, optimizer, batch, reward, loss_function, order, on_policy=True):
    """
    Time reward + forward + backward + clipping + Adam, excluding batch creation.
    """
    start = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    spins, conditions = batch
    fields = conditions["fields"]
    couplings = conditions["couplings"]
    if not on_policy:
        trajectory = score_trajectory(model, spins, fields, couplings, order) # uniform sampling
    else:
        spins = sample(model, fields, couplings, generator=None, order=order)
        trajectory = score_trajectory(model, spins, fields, couplings, order)
    loss = loss_function(trajectory, reward(spins, fields, couplings))
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite trajectory-balance loss.")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    optimizer.step()
    duration = time.perf_counter() - start
    return float(loss.detach()), duration

def train(experiment, config, logger):
    if experiment.get("grid_size_training", False):
        from cond_gfn.training.grid_sizes import train_grid_sizes
        return train_grid_sizes(experiment, config, logger)
    settings, seed = config["training"], config["seed"]
    models, optimizers = experiment["models"], experiment["optimizers"]
    stream = experiment["stream"]
    seconds, steps = dict.fromkeys(models, 0.0), dict.fromkeys(models, 0)
    history = {name: [] for name in models}
    started = time.perf_counter()
    evaluation_seconds = 0.0

    def record(name):
        nonlocal evaluation_seconds
        begin = time.perf_counter()
        model = models[name]
        was_training = model.training
        model.eval()
        per_grid_size = {}

        try:
            if experiment.get("grid_size_training", False):
                per_context = []

                for grid_size, conditions in experiment["held_out"].items():
                    size_mean, size_rows = evaluate(
                        model, conditions, config["evaluation"]["method"], experiment["reward"], experiment["order"],
                        **config["evaluation"].get("approximation", {})
                    )

                    per_grid_size[str(grid_size)] = size_mean
                    per_context.extend({"grid_size": grid_size, **row} for row in size_rows)
                    logger.log(steps[name], f"{name}/validation/{grid_size}x{grid_size}", size_mean, seconds[name])

                first = next(iter(per_grid_size.values()))
                mean = {key: sum(result[key] for result in per_grid_size.values()) / len(per_grid_size) for key in first}

            else:
                mean, per_context = evaluate(
                    model, experiment["held_out"], config["evaluation"]["method"], experiment["reward"], experiment["order"],
                    **config["evaluation"].get("approximation", {})
                )

        finally:
            model.train(was_training)
            evaluation_seconds += time.perf_counter() - begin

        entry = dict(steps=steps[name], training_seconds=seconds[name], **mean, per_context=per_context)

        if experiment.get("grid_size_training", False):
            entry["per_grid_size"] = per_grid_size

        history[name].append(entry)
        logger.log(steps[name], f"{name}/validation", mean, seconds[name])
        return entry

    def update(name, batch, phase):
        loss, duration = training_step(models[name], optimizers[name], batch, experiment["reward"], experiment["loss"], experiment["order"])
        seconds[name] += duration
        steps[name] += 1
        logger.log(steps[name], f"{name}/{phase}", {"loss": loss, "step_seconds": duration}, seconds[name])
        return duration

    def save(name, phase, active_stream):
        path = logger.directory / "checkpoints" / f"{name}_{phase}.pt"
        save_checkpoint(path, models[name], optimizers[name], active_stream, torch.Generator().manual_seed(123456), steps[name], seconds[name], {**config, "checkpoint_backbone": name, "checkpoint_phase": phase})

    for name, model in models.items():
        record(name)
        warm_model = copy.deepcopy(model)
        warm_optimizer = torch.optim.Adam(warm_model.parameters(), lr=settings["lr"])
        if experiment.get("grid_size_training", False): 
            warm_stream = experiment["make_stream"](seed + 4)
            warmup_steps = 2 * len(experiment["train"])
        else:
            warm_stream = BatchStream(seed + 4, experiment["train"], settings["batch_size"], sample_examples=sample_spins_uniform)
            warmup_steps = 5

        for _ in range(warmup_steps):
            training_step(warm_model, warm_optimizer, warm_stream.next(), experiment["reward"], experiment["loss"], experiment["order"])
        
        
        del warm_model, warm_optimizer

    for step in range(1, settings["steps"] + 1):
        batch = stream.next()
        names = list(models) if step % 2 else list(reversed(models))
        for name in names:
            update(name, batch, "paired")
        if step % settings["eval_every"] == 0 or step == settings["steps"]:
            for name in models:
                record(name)
            print(f"step {step}: " + ", ".join(f"{name} metric={history[name][-1]['metric']:.4f}" for name in models))
    equal_steps = {name: history[name][-1] for name in models}
    for name in models:
        save(name, "equal_steps", stream)

    budget = max(seconds.values())
    for name in models:
        # continuation = BatchStream( seed + 3,  experiment["train"],  settings["batch_size"],  sample_examples=sample_spins_uniform,)
        # continuation.load_state_dict(stream.state_dict())
        if experiment.get("grid_size_training", False):
            continuation = experiment["make_stream"](seed + 3)
        else:
            continuation = BatchStream(seed + 3, experiment["train"], settings["batch_size"], sample_examples=sample_spins_uniform)

        continuation.load_state_dict(stream.state_dict())
        
        
        max_duration = 0.0
        while settings["equal_time"] and seconds[name] < budget:
            if steps[name] >= settings["max_steps"]:
                raise RuntimeError("Equal-time extension hit max_steps; increase it.")
            max_duration = max(max_duration, update(name, continuation.next(), "time_extension"))
            if steps[name] % settings["eval_every"] == 0:
                record(name)
        if seconds[name] - budget > max_duration + 1e-6:
            raise RuntimeError("Time-budget overshoot exceeded one optimizer step.")
        if history[name][-1]["steps"] != steps[name]:
            record(name)
        save(name, "final", continuation)

    evaluation = config["evaluation"]
    benchmarks = {}
    if experiment.get("grid_size_training", False):
        benchmark_conditions = experiment["test"] if evaluation.get("test_at_end", True) else experiment["held_out"]
        for name, model in models.items():
            benchmarks[name] = {}
            for grid_size, conditions in benchmark_conditions.items():
                benchmarks[name][str(grid_size)] = sampling_benchmark( model, conditions, evaluation["sample_count"], evaluation["benchmark_repeats"], None, experiment["order"] )
    else:
        for name, model in models.items():
            benchmarks[name] = sampling_benchmark( model, experiment["held_out"], evaluation["sample_count"], evaluation["benchmark_repeats"], experiment["task"], experiment["order"] )

    # benchmarks = {
    #     name: sampling_benchmark(
    #         model,
    #         conditions=experiment["held_out"],
    #         count=evaluation["sample_count"],
    #         repeats=evaluation["benchmark_repeats"],
    #         task=experiment["task"],
    #         order=experiment["order"],
    #     )
    #     for name, model in models.items()
    # }
    samples_folder = logger.directory / "samples"
    samples_folder.mkdir(exist_ok=True)

    if experiment.get("grid_size_training", False):
        for name, model in models.items():
            model.eval()
            for grid_size, size_conditions in benchmark_conditions.items():
                conditions = {key: value[:1].expand(evaluation["sample_count"], *value.shape[1:]) for key, value in size_conditions.items()}
                generator = torch.Generator().manual_seed(123456)
                with torch.no_grad():
                    draws = experiment["sampler"](model, conditions, generator)
                payload = {"samples": draws, "conditions": conditions, "grid_size": grid_size}
                torch.save(payload, samples_folder / f"{name}_{grid_size}x{grid_size}.pt")

    else:
        conditions = {key: value[:1].expand(evaluation["sample_count"], *value.shape[1:]) for key, value in experiment["held_out"].items()}
        for name, model in models.items():
            model.eval()
            generator = torch.Generator().manual_seed(123456)
            with torch.no_grad():
                draws = experiment["sampler"](model, conditions, generator)
            torch.save({"samples": draws, "conditions": conditions}, samples_folder / f"{name}.pt")
    
    if evaluation["method"] == "exact_enumeration":
        export_distribution(samples_folder / "distribution.csv", models, experiment["held_out"]["fields"], experiment["held_out"]["couplings"], experiment["reward"], experiment["order"])
    
    logger.write("contexts.json", { split: {  name: values.tolist() for name, values in experiment[split].items() }  for split in ("train", "held_out")})
    result = dict(seed=seed, equal_time_budget_seconds=budget, equal_steps=equal_steps,  final={name: history[name][-1] for name in models},  sampling_benchmark=benchmarks, history=history)
    logger.write("comparison.json", result)
    summary = {"seed": seed, "wall_seconds": time.perf_counter() - started, "evaluation_seconds": evaluation_seconds}
    for name in models:
        summary[f"{name}_parameters"] = parameter_count(models[name])
        for phase in ("equal_steps", "final"):
            for key, value in result[phase][name].items():
                if key != "per_context":
                    summary[f"{name}_{phase}_{key}"] = value
    logger.write("summary.json", summary)
    return summary