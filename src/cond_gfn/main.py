"""

The training behavior is controlled by:

```config.yaml
training:
  independent_per_context: true
```

- **independent_per_context Flag omitted or `false`:** conditional FFN and FNO train, using all training contexts and evaluating on held-out contexts.
- **independent_per_context Flag `true`:** requires `backbones: [ffn]` and creates a separate unconditional model for each test condition. 

"""
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import uuid
import torch
import yaml
import shutil

from cond_gfn.setup.build_experiment import build_experiment
from cond_gfn.setup.validate_config import validate_config
from cond_gfn.tracking.collect_metrics import collect_metrics, metadata
from cond_gfn.tracking.run_logger import RunLogger
from cond_gfn.training.checkpoints import load_checkpoint
from cond_gfn.training.evaluation import aggregate_summaries, evaluate, verify_ising
from cond_gfn.training.trainer import train
from cond_gfn.data.examples import BatchStream, sample_spins_uniform

from cond_gfn.models.fno import FNO
from cond_gfn.models.ffn import FFN
from cond_gfn.models.padded_ffn import PaddedFFN
from cond_gfn.models.fno2d import FNO2D
from cond_gfn.models.conditional_ffn import ConditionalMLP

# Collects model hyperparams from the config files. If no hyperparams are specified, defaults to the values here. 
BACKBONES = {
    "fno": (lambda sites, model_hyperparams: FNO(
            width=model_hyperparams.get("width", 24),
            modes=model_hyperparams.get("modes", 4),
            layers=model_hyperparams.get("layers", 2),
            in_channels=model_hyperparams.get("in_channels", 6),
            log_z_per_site=model_hyperparams.get("log_z_per_site", False),
        ), 1000, ),
    "conditional_ffn": (lambda sites, model_hyperparams: ConditionalMLP(sites, **model_hyperparams), 2000), 
    "ffn": (lambda sites, model_hyperparams: FFN(sites, **model_hyperparams), 3000),
    "fno2d": (lambda sites, model_hyperparameters: FNO2D(**model_hyperparameters), 4000),
    }


def merge_config(base, override):
    """
    Handles args inputted directly into CLI; these will override your config file. 
    """
    result = copy.deepcopy(base)
    for key, value in override.items():
        result[key] = merge_config(result[key], value) if isinstance(value, dict) and key in result else value
    return result

def load_config(path, visited=None):
    path = Path(path).resolve()
    visited = set() if visited is None else visited
    if path in visited:
        raise ValueError("Configuration inheritance contains a cycle.")
    visited.add(path)
    config = yaml.safe_load(path.read_text())
    parent = config.pop("extends", None)
    if parent:
        print("Warning: CLI inputs could be overriding your config file. Common in smoke testing.")
        return merge_config(load_config(path.parent / parent, visited), config) # Handles args inputted directly into CLI; these will override your config file. 
    else:
        return config


def single_context(conditions, index, count):
    """
    For the traditional GFN comparison only. 

    single_context handles selecting one context for training the GFN baseline. 

    Rebuilding each time creates fresh model weights, log Z, and optimizer.
    """
    selected = {}
    for name, values in conditions.items():
        selected[name] = values if values.ndim == 0 else values[index:index + 1].clone()
    return selected

# Main
def main(command=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "evaluate", "collect", "verify"])
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--backbones", nargs="+")
    parser.add_argument("--output", default=None, help="Project-relative output folder or collection CSV")
    
    arguments = sys.argv[1:] if command is None else [command, *sys.argv[1:]]
    args = parser.parse_args(arguments)
    
    if args.command == "verify":
        verify_ising()
        return
    
    root = args.project_root.resolve()
    config = load_config(root / args.config)

    # Get the number of train/test context directly from temperature lists, not from hte config file for temperature holdouts. 
    temperature = config["data"].get("temperature")
    if temperature is not None:
        config["data"]["train_contexts"] = len(temperature["train"])
        config["data"]["test_contexts"] = len(temperature["test"])

    if args.steps is not None:
        config["training"]["steps"] = args.steps
    if args.seeds is not None:
        config["seeds"] = args.seeds
    if args.backbones is not None:
        config["model"]["backbones"] = args.backbones
    if args.output is not None:
        output = Path(args.output)
        if output.is_absolute() or ".." in output.parts:
            parser.error("--output must stay inside the project.")
        if args.command == "train":
            config["output_dir"] = args.output
    
    # Run a check on the config file
    validate_config(config)

    torch.set_num_threads(config["threads"])

    if args.command == "evaluate":
        if args.checkpoint is None:
            parser.error("evaluate requires --checkpoint")
        path = root / args.checkpoint
        saved = torch.load(path, map_location="cpu", weights_only=False)
        config = saved["config"]
        torch.set_num_threads(config["threads"])
        experiment = build_experiment(config, BACKBONES)
        index = config.get("baseline_context_index")
        if index is not None:
            experiment["held_out"] = single_context(experiment["held_out"], index, config["data"]["test_contexts"])
        model = experiment["models"][config["checkpoint_backbone"]]
        load_checkpoint(path, model, None, None, None)
        model.eval()
        if experiment.get("grid_size_training", False):
            metrics = {}
            for grid_size, conditions in experiment["held_out"].items():
                metrics[str(grid_size)], _ = evaluate(model, conditions=conditions, method=config["evaluation"]["method"], reward=experiment["reward"], order=experiment["order"], **config["evaluation"].get("approximation", {}))
        else:
            metrics, _ = evaluate(model, conditions=experiment["held_out"], method=config["evaluation"]["method"], reward=experiment["reward"], order=experiment["order"], **config["evaluation"].get("approximation", {}))
        print(json.dumps(metrics, indent=2))
        return

    independent = config["training"].get("independent_per_context", False)
    if independent and config["model"]["backbones"] != ["ffn"]:
        parser.error("Independent baseline mode requires backbones: [ffn].")
    indices = range(config["data"]["test_contexts"]) if independent else [None]

    for seed in config["seeds"]:
        for index in indices:
            # Create a separate configuration for each seed and target condition.
            config_for_1_seed = copy.deepcopy(config)
            config_for_1_seed["seed"] = seed
            if independent:
                config_for_1_seed["baseline_context_index"] = index

            random.seed(seed)
            experiment = build_experiment(config_for_1_seed, BACKBONES)

            # Training procedure for the independent GFN baseline.
            if independent:
                context = single_context(experiment["held_out"], index, config["data"]["test_contexts"])
                experiment["train"] = context
                experiment["held_out"] = context
                experiment["stream"] = BatchStream(seed + 3, context, config_for_1_seed["training"]["batch_size"], sample_examples=sample_spins_uniform)

            context_tag = "" if index is None else f"_context{index:02d}"
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

            # Save the configuration, metadata, and training results.
            id_run = f"{timestamp}_seed{seed}{context_tag}_{uuid.uuid4().hex[:8]}"
            logger = RunLogger(root / config_for_1_seed["output_dir"] / id_run)
            (logger.directory / "config.yaml").write_text(yaml.safe_dump(config_for_1_seed, sort_keys=False))
            shutil.copy2(root / args.config, logger.directory / f"source_{Path(args.config).name}")
            logger.write("metadata.json", metadata(root, experiment))
            summary = train(experiment, config_for_1_seed, logger)
            print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()