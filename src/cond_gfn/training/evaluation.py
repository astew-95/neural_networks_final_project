"""Evaluation Metrics, KL, and log-normalizer error for Ising systems."""
import csv
import hashlib
import inspect
import json
import tempfile
from pathlib import Path
import statistics
import time
import torch
from cond_gfn.data.examples import all_configurations
from cond_gfn.gfn.sampling import sample, trajectory_log_prob
from cond_gfn.ordering.fixed import assignment_order
from cond_gfn.rewards.ising_reward import log_reward

_MCMC_REFERENCE_CACHE = {}

@torch.no_grad()
def exact_evaluate( policy, conditions, reward=log_reward, order=assignment_order):
    """
    Evaluate using Exact ennumeration. Returns 
    """
    fields = conditions["fields"]
    couplings = conditions["couplings"]
    configurations = all_configurations(fields.shape[-1], fields.device)
    rows = []
    for field, coupling in zip(fields, couplings):
        repeated_fields = field[None].expand(len(configurations), -1)
        repeated_couplings = coupling.expand(len(configurations))
        log_rewards = reward(configurations, repeated_fields, repeated_couplings)
        target_log_prob = log_rewards.log_softmax(0)
        model_log_prob, log_normalizer = trajectory_log_prob(
            policy, configurations, repeated_fields, repeated_couplings, order)
        model_prob, target_prob = model_log_prob.exp(), target_log_prob.exp()
        if not torch.allclose(model_prob.sum(), model_prob.new_tensor(1.), atol=2e-5):
            raise RuntimeError("Terminal probabilities do not sum to one.")
        rows.append({
            "metric": float(0.5 * (target_prob - model_prob).abs().sum()),
            "kl_pi_q": float((target_prob * (target_log_prob - model_log_prob)).sum()),
            "log_z_abs_error": float((log_normalizer[0] - log_rewards.logsumexp(0)).abs()),
        })
    return rows


@torch.no_grad()
def metropolis_evaluator(policy, conditions, reward=log_reward, order=assignment_order, *, model_samples=1024, mcmc_chains=128, burn_in_sweeps=500, reference_draws=100, thinning_sweeps=5, seed=123456):
    """Compare model observables with a finite-run Metropolis reference."""
    counts = (model_samples, mcmc_chains, reference_draws, thinning_sweeps)
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 1 for value in counts):
        raise ValueError("Sample counts and thinning_sweeps must be positive integers.")
    if not isinstance(burn_in_sweeps, int) or isinstance(burn_in_sweeps, bool) or burn_in_sweeps < 0:
        raise ValueError("burn_in_sweeps must be a nonnegative integer.")
    if mcmc_chains < 2:
        raise ValueError("Use at least two MCMC chains.")
    if conditions["fields"].device.type != "cpu":
        raise NotImplementedError("This evaluator currently supports CPU only.")

    def observables(spins, fields, couplings):
        magnetization = spins.mean(-1)
        return torch.stack([magnetization, magnetization.abs(), reward(spins, fields, couplings) / spins.shape[-1]], dim=-1)

    rows = []
    was_training = policy.training
    policy.eval()

    try:
        for context_index, (field, coupling) in enumerate(zip(conditions["fields"], conditions["couplings"])):
            sites = field.numel()
            reference_rng = torch.Generator().manual_seed(seed + 2 * context_index)
            model_rng = torch.Generator().manual_seed(seed + 2 * context_index + 1)
            cache_directory = Path("results/runs/mcmc_references")
            cache_directory.mkdir(parents=True, exist_ok=True)
            cache_description = {
                "fields": field.detach().cpu().tolist(),
                "field_dtype": str(field.dtype),
                "coupling": float(coupling),
                "coupling_dtype": str(coupling.dtype),
                "mcmc_chains": mcmc_chains,
                "burn_in_sweeps": burn_in_sweeps,
                "reference_draws": reference_draws,
                "thinning_sweeps": thinning_sweeps,
                "reference_seed": seed + 2 * context_index,
                "reward_source": inspect.getsource(reward),
                "evaluator_source": inspect.getsource(metropolis_evaluator),
                "torch_version": str(torch.__version__),
            }
            cache_hash = hashlib.sha256(json.dumps(cache_description, sort_keys=True).encode()).hexdigest()
            reference_path = cache_directory / f"{cache_hash}.pt"

            if cache_hash not in _MCMC_REFERENCE_CACHE and reference_path.exists():
                saved_reference = torch.load(reference_path, map_location="cpu", weights_only=True)
                _MCMC_REFERENCE_CACHE[cache_hash] = (saved_reference["mean"], saved_reference["se"])

            if cache_hash not in _MCMC_REFERENCE_CACHE:
                # Independent chains start from uniformly random configurations.
                reference_fields = field[None].expand(mcmc_chains, -1)
                reference_couplings = coupling.expand(mcmc_chains)
                spins = (torch.randint(2, (mcmc_chains, sites), generator=reference_rng).float() * 2 - 1).to(field)
                current_log_reward = reward(spins, reference_fields, reference_couplings)
                chain_indices = torch.arange(mcmc_chains)

                def advance(sweeps):
                    nonlocal spins, current_log_reward
                    # One sweep means sites attempted flips per chain.
                    for _ in range(sweeps * sites):
                        selected_sites = torch.randint(sites, (mcmc_chains,), generator=reference_rng)
                        proposals = spins.clone()
                        proposals[chain_indices, selected_sites] *= -1
                        proposed_log_reward = reward(proposals, reference_fields, reference_couplings)
                        log_acceptance = proposed_log_reward - current_log_reward
                        log_uniform = torch.rand(mcmc_chains, generator=reference_rng).log()
                        accepted = log_uniform < log_acceptance
                        spins[accepted] = proposals[accepted]
                        current_log_reward = torch.where(accepted, proposed_log_reward, current_log_reward)

                advance(burn_in_sweeps)

                # Average within each chain, then across independent chains.
                chain_totals = torch.zeros(mcmc_chains, 3, dtype=torch.float64)
                for _ in range(reference_draws):
                    advance(thinning_sweeps)
                    chain_totals += observables(spins, reference_fields, reference_couplings).double()

                chain_means = chain_totals / reference_draws
                reference_mean = chain_means.mean(0)
                reference_se = chain_means.std(0, unbiased=True) / mcmc_chains ** 0.5

                with tempfile.NamedTemporaryFile(dir=cache_directory, suffix=".tmp", delete=False) as temporary:
                    torch.save({"mean": reference_mean, "se": reference_se}, temporary)
                    temporary_path = Path(temporary.name)
                temporary_path.replace(reference_path)
                _MCMC_REFERENCE_CACHE[cache_hash] = (reference_mean, reference_se)

            reference_mean, reference_se = _MCMC_REFERENCE_CACHE[cache_hash]

            model_fields = field[None].expand(model_samples, -1)
            model_couplings = coupling.expand(model_samples)
            draws = sample(policy, model_fields, model_couplings, model_rng, order=order)
            model_values = observables(draws, model_fields, model_couplings).double()
            model_mean = model_values.mean(0)

            errors = (model_mean - reference_mean).abs()
            rows.append({
                # Keep "metric" for compatibility with the current trainer.
                "metric": float(errors[1]),
                "magnetization_abs_error": float(errors[0]),
                "log_reward_per_site_abs_error": float(errors[2]),
                "reference_abs_magnetization_se": float(reference_se[1]),
            })
    finally:
        policy.train(was_training)

    return rows


def evaluate(policy, conditions, method, reward=log_reward, order=assignment_order, **evaluation_options):
    """
    Public Evaluate function used by model. Takes in conditions and the evaluation method and returns data in the same form irrespective of method or conditions. 

    Methods:    The method of evaluation. Could be exact ennumeration, approximation, etc. 
    Conditions: List of Tuples containing pairs of conditions. 


    Every method returns the rows, mean structure:
    
    rows = [  # One dictionary per condition tuple:
    {
        "metric": ...,
        "kl_pi_q": ...,
        "log_z_abs_error": ...,
    },
    ]

    mean = { # Same keys, averaged across conditions. }
    """

    ### All possible methods of evaluation here! They all return rows containing one dictionary   ######## 
    ########  per evaluated condition, with its metric, kl_pi_q, and log_z_abs_error values.      ######## 
    
    evaluators = {
        "exact_enumeration": exact_evaluate,
        "mcmc_observables": metropolis_evaluator
    }
    ######################################## 

    if method not in evaluators:
        raise ValueError(f"Unsupported evaluation method: {method}")

    # Run our choice of evaluator
    rows = evaluators[method](policy, conditions, reward, order, **evaluation_options)
    if not rows:
        raise ValueError("Evaluation returned no condition results.")


    # Calculate averages over the resulting metrics for a particular set of conditions.
    try:
        mean = {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}
    except:
        print("Warning, mean calculation contains NoneTypes")
        mean = { key: (  sum(row[key] for row in rows) / len(rows) if all(row[key] is not None for row in rows) else None ) for key in rows[0] }
    
    return mean, rows

    




@torch.no_grad()
def sampling_benchmark(policy, conditions, count=512, repeats=3, task=None, order=assignment_order):
    """
    Original independent-RNG warmup and median sequential sampling throughput.
    """
    policy.eval()
    generator = torch.Generator().manual_seed(123456)
    fields = conditions["fields"][:1].expand(count, -1)
    couplings = conditions["couplings"][:1].expand(count)
    sample(policy, fields, couplings, generator, task, order)
    durations = []
    for _ in range(repeats):
        begin = time.perf_counter()
        draws = sample(policy, fields, couplings, generator, task, order)
        durations.append(time.perf_counter() - begin)
        if not bool(((draws == -1) | (draws == 1)).all()):
            raise RuntimeError("Invalid sampled configuration.")
    duration = statistics.median(durations)
    return dict(batch_size=count, median_seconds=duration, samples_per_second=count / duration)


@torch.no_grad()
def export_distribution(path, models, fields, couplings, reward, order):
    """
    Text
    """
    configurations = all_configurations(fields.shape[-1], fields.device)
    fields = fields[:1].expand(len(configurations), -1)
    couplings = couplings[:1].expand(len(configurations))
    target = reward(configurations, fields, couplings).softmax(0)
    predictions = {name: trajectory_log_prob(model, configurations, fields, couplings, order)[0].exp() for name, model in models.items()}
    with path.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["configuration", "target", *models])
        for index, configuration in enumerate(configurations):
            label = "".join(str(int(value)) for value in (configuration + 1) / 2)
            writer.writerow([label, float(target[index]), *[float(predictions[name][index]) for name in models]])

def aggregate_summaries(rows):
    """
    Mean and sample standard deviation for numeric fields shared by all runs.
    """
    if not rows:
        return {}
    common = set.intersection(*(set(row) for row in rows))
    result = {}
    for key in sorted(common - {"seed"}):
        values = [row[key] for row in rows]
        if all(isinstance(value, (int, float)) for value in values):
            result[key] = dict(mean=statistics.mean(values),
                               std_across_seeds=statistics.stdev(values) if len(values) > 1 else None)
    return result

def verify_ising(num_sites=9):
    """
    Ising Mathematical/fairness checker
    """
    from cond_gfn.data.energy_conditioning import generate_fields_and_couplings
    from cond_gfn.data.examples import BatchStream
    from cond_gfn.encoders.spin_encoder import input_features
    from cond_gfn.models.conditional_ffn import ConditionalMLP
    from cond_gfn.models.fno import FNO
    from cond_gfn.policies.forward import ForwardPolicy
    # print("todo")
    return None