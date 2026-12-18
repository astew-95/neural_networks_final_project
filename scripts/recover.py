"""
AI Generated Code to Recover grid-size results from runs that timed out. 

Runs save best-validation model checkpoints.

Save as scripts/recover.py and run with --run-dir pointing to the ORIGINAL run.
Writes summary-recovered.json and comparison-recovered.yaml in that same folder.
No training is performed. Original logs, configs, metadata and checkpoints are untouched.
Only load checkpoints from your own trusted runs (weights_only=False is required).
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch
import yaml
from cond_gfn.gfn.sampling import sample
from cond_gfn.models.conditional_ffn import parameter_count
from cond_gfn.run import load_config, metadata
from cond_gfn.setup.build_experiment import build_experiment
from cond_gfn.training.evaluation import evaluate, sampling_benchmark


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def write_yaml(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(yaml.safe_dump(value, sort_keys=False, allow_unicode=True))
    temporary.replace(path)


def read_metrics(path, model_names, validation_sizes, training_sizes):
    """Recover validation history and completed updates without retaining every loss."""
    grouped = defaultdict(dict)
    latest = {}
    grid_by_step = {}

    if path.exists():
        with path.open() as handle:
            for line in handle:
                if "/validation" not in line and '"grid_size"' not in line and '"step_seconds"' not in line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                parts = row.get("split", "").split("/")
                if len(parts) < 2 or parts[0] not in model_names:
                    continue
                name = parts[0]
                step = row["step"]

                if parts[1] == "paired":
                    if row["metric"] == "step_seconds":
                        latest[name] = {"steps": step, "training_seconds": row["elapsed_seconds"]}
                    elif row["metric"] == "grid_size":
                        grid_by_step[step] = int(row["value"])
                    continue

                if parts[1] != "validation" or len(parts) not in (2, 3):
                    continue
                entry = grouped[name].setdefault(step, {"steps": step, "training_seconds": row["elapsed_seconds"], "per_grid_size": {}})
                if len(parts) == 2:
                    entry[row["metric"]] = row["value"]
                else:
                    side = parts[2].split("x")[0]
                    entry["per_grid_size"].setdefault(side, {})[row["metric"]] = row["value"]

    histories = {}
    for name in model_names:
        histories[name] = []
        for step, entry in sorted(grouped[name].items()):
            if "metric" not in entry or any("metric" not in entry["per_grid_size"].get(str(L), {}) for L in validation_sizes):
                continue
            entry["per_context"] = [{"grid_size": int(L), **metrics} for L, metrics in entry["per_grid_size"].items()]
            entry["per_grid_size"] = {L: {**metrics, "per_context": [dict(metrics)]} for L, metrics in entry["per_grid_size"].items()}
            histories[name].append(entry)

    common_step = min(latest[name]["steps"] for name in model_names) if all(name in latest for name in model_names) else None
    counts = Counter(L for step, L in grid_by_step.items() if common_step is not None and step <= common_step)
    complete_size_log = common_step is not None and sum(step <= common_step for step in grid_by_step) == common_step
    updates = {str(L): counts[L] for L in training_sizes} if complete_size_log else None
    return histories, latest, common_step, updates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    config = load_config(run_dir / "config.yaml")
    names = config["model"]["backbones"]
    paths = {name: run_dir / "checkpoints" / f"{name}_best_validation.pt" for name in names}
    for path in paths.values():
        if not path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {path}")

    torch.set_num_threads(config.get("threads", 1))
    experiment = build_experiment(config)
    models = experiment["models"]
    evaluation = config["evaluation"]
    if evaluation["method"] != "mcmc_observables":
        raise ValueError("This recovery script expects mixed-grid MCMC evaluation.")
    for pools in (experiment["held_out"], experiment["test"]):
        if any(conditions["fields"].shape[0] != 1 for conditions in pools.values()):
            raise ValueError("Expected one physical condition per lattice size.")

    started = time.perf_counter()
    evaluation_seconds = 0.0
    history, latest, common_step, updates = read_metrics(run_dir / "metrics.jsonl", names, experiment["held_out"], experiment["train"])
    last_validation = {name: entries[-1] for name, entries in history.items() if entries}
    common_validation_steps = set.intersection(*(set(entry["steps"] for entry in history[name]) for name in names))
    common_validation_step = max(common_validation_steps) if common_validation_steps else None
    equal_steps = {}
    if common_validation_step is not None:
        equal_steps = {name: next(entry for entry in history[name] if entry["steps"] == common_validation_step) for name in names}

    result = {
        "seed": config["seed"],
        "shared_paired_batch_sha256": None,
        "updates_by_grid_size": updates,
        "equal_steps": equal_steps,
        "final": last_validation,
        "best_validation": {},
        "selected_checkpoints": {},
        "test": {},
        "sampling_benchmark_split": "test",
        "sampling_benchmark": {},
        "history": history,
        "recovered_from_interrupted_run": True,
        "training_complete": False,
        "source_run": str(run_dir),
        "planned_training_steps": config["training"]["steps"],
        "last_logged_training": latest,
        "training_steps_completed_by_all_models": common_step,
        "equal_steps_definition": "Last complete validation step shared by all models before interruption.",
        "final_definition": "Last complete recorded validation per model; not the requested training endpoint.",
        "paired_batch_sha256_note": "The final stream hash was not saved at interruption and is not reconstructed.",
        "recovery_started_utc": datetime.now(timezone.utc).isoformat(),
        "recovery_environment": metadata(PROJECT_ROOT, experiment),
        "recovery_evaluation_complete": False,
    }
    comparison_path = run_dir / "comparison-recovered.yaml"
    partial_path = run_dir / "comparison-recovered.partial.yaml"
    summary_path = run_dir / "summary-recovered.json"
    recovery_log = run_dir / "metrics-recovered.jsonl"
    samples_folder = run_dir / "samples-recovered"
    samples_folder.mkdir(exist_ok=True)
    write_yaml(partial_path, result)
    print(f"Original run: {run_dir}", flush=True)
    print("Evaluation only. Original files and saved MCMC settings are unchanged.", flush=True)

    def log_metrics(step, split, metrics, elapsed):
        with recovery_log.open("a") as handle:
            for metric, value in metrics.items():
                record = {"step": step, "split": split, "metric": metric, "value": float(value), "elapsed_seconds": elapsed}
                handle.write(json.dumps(record) + "\n")

    def evaluate_pool(name, pools, split, state):
        nonlocal evaluation_seconds
        begin = time.perf_counter()
        entry = {"steps": state["step"], "training_seconds": state["elapsed_seconds"], "per_grid_size": {}, "per_context": []}
        destination = "test" if split == "test" else "best_validation"
        result[destination][name] = entry
        try:
            for L, conditions in pools.items():
                print(f"Evaluating {name}: {split} {L}x{L}, checkpoint step {state['step']}", flush=True)
                mean, rows = evaluate(models[name], conditions, evaluation["method"], experiment["reward"], experiment["order"], **evaluation.get("approximation", {}))
                entry["per_grid_size"][str(L)] = {**mean, "per_context": rows}
                entry["per_context"].extend({"grid_size": L, **row} for row in rows)
                values = entry["per_grid_size"].values()
                entry.update({key: sum(item[key] for item in values) / len(entry["per_grid_size"]) for key in mean})
                log_metrics(state["step"], f"{name}/{split}/{L}x{L}", mean, state["elapsed_seconds"])
                write_yaml(partial_path, result)
        finally:
            evaluation_seconds += time.perf_counter() - begin
        return entry

    for name in names:
        state = torch.load(paths[name], map_location="cpu", weights_only=False)
        for key in ("seed", "task", "data", "model", "loss"):
            if state["config"].get(key) != config.get(key):
                raise ValueError(f"Checkpoint/run configuration mismatch for {name}: {key}")
        models[name].load_state_dict(state["model"])
        models[name].eval()
        selected = {"phase": "best_validation", "step": state["step"], "path": str(paths[name].relative_to(run_dir)), "training_seconds": state["elapsed_seconds"]}
        result["selected_checkpoints"][name] = selected
        recorded = next((entry for entry in history[name] if entry["steps"] == state["step"]), None)
        if recorded is not None:
            result["best_validation"][name] = recorded
        else:
            evaluate_pool(name, experiment["held_out"], "validation_recomputed", state)
        print(f"Loaded {name} at step {state['step']}", flush=True)
        evaluate_pool(name, experiment["test"], "test", state)
        result["sampling_benchmark"][name] = {}

        for L, conditions in experiment["test"].items():
            print(f"Benchmarking and saving {name}: {L}x{L}", flush=True)
            result["sampling_benchmark"][name][str(L)] = sampling_benchmark(
                models[name], conditions, evaluation["sample_count"], evaluation["benchmark_repeats"], None, experiment["order"]
            )
            expanded = {key: value[:1].expand(evaluation["sample_count"], *value.shape[1:]) for key, value in conditions.items()}
            generator = torch.Generator().manual_seed(123456)
            with torch.no_grad():
                draws = sample(models[name], expanded["fields"], expanded["couplings"], generator, order=experiment["order"])
            payload = {"samples": draws.cpu(), "grid_size": L, "conditions": expanded, "checkpoint": selected}
            torch.save(payload, samples_folder / f"{name}_{L}x{L}.pt")
            write_yaml(partial_path, result)

    result["recovery_evaluation_complete"] = True
    result["recovery_wall_seconds"] = time.perf_counter() - started
    result["recovery_evaluation_seconds"] = evaluation_seconds
    write_yaml(comparison_path, result)
    summary = {
        "seed": config["seed"],
        "wall_seconds": None,
        "evaluation_seconds": None,
        "paired_batch_sha256": None,
        "recovered_from_interrupted_run": True,
        "training_complete": False,
        "planned_training_steps": config["training"]["steps"],
        "training_steps_completed_by_all_models": common_step,
        "recovery_wall_seconds": result["recovery_wall_seconds"],
        "recovery_evaluation_seconds": evaluation_seconds,
    }
    if updates is not None:
        for L, count in updates.items():
            summary[f"training_updates_{L}x{L}"] = count
    for name in names:
        summary[f"{name}_parameters"] = parameter_count(models[name])
        if name in latest:
            summary[f"{name}_last_logged_training_steps"] = latest[name]["steps"]
        for phase, entries in (("final_validation", last_validation), ("best_validation", result["best_validation"]), ("test", result["test"])):
            if name not in entries:
                continue
            for key, value in entries[name].items():
                if isinstance(value, (int, float)):
                    summary[f"{name}_{phase}_{key}"] = value
            for L, metrics in entries[name]["per_grid_size"].items():
                for key, value in metrics.items():
                    if isinstance(value, (int, float)):
                        summary[f"{name}_{phase}_{L}x{L}_{key}"] = value
    write_json(summary_path, summary)
    write_yaml(partial_path, result)
    print(f"Recovered comparison: {comparison_path}", flush=True)
    print(f"Recovered summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
