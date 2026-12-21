# Conditional GFlowNet and Neural Operators Code

# Abstract

Neural Networks have been utilized in the field of Reinforcement Learning to produce state of the art methods for selecting an action given previous state and action pairs, including methods like Q-Learning and Deep Reinforcement Learning. Recently, a new method for sampling action values according to a probability distribution is Generative Flow Networks (GFlowNets), which train by generating sequences and receiving a reward at the terminal state. In this paper, we implement a conditional feed forward network and a Fourier neural operator as the backbone of a GFlowNet and compare their performance on a fixed-order Ising Model sequence generation task to a traditional Generative Flow Network on unseen energy conditions. Our results show new GflowNet architectures could provide promising new avenues for learning a family of reward functions or spatial structures.


## Install and run

Use Python 3.10 or newer. Run these commands from this project folder:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m neural_networks_final_project.run verify
python scripts/train.py --config configs/CHOOSE_YOUR_CONFIG_FILE
```

On Windows, activate with `.venv\Scripts\activate` instead. 


# Running Config Files

Running config files is the recommended way to run the project. Config files contain all the information about a run and are located in `neural_networks_final_project/configs`. There is a helper bash script to run a config file. To run the smoke test config file, use 

```
chmod +x scripts/run_config.sh 
bash scripts/run_config.sh  smoke_test.yaml
```



# Use CLI Arguments and Defaults

To run train.py with a single backbone using CLI arguments: 

```bash
python scripts/train.py --steps 10 --seeds 7
python scripts/train.py --steps 10 --seeds 7 --backbones conditional_ffn
python scripts/train.py --steps 10 --seeds 7 --backbones fno
```

To launch from another folder you can pass the argument `--project-root /path/to/cond_gfn`.
Dependencies are declared in `pyproject.toml`


# About Tasks

I wanted to make the code as versatile as possible, perhaps generalizing to other tasks like molecule generation. 

The **Base Class for the GFlowNet Task** is very simple, and can be extended to other tasks:

```
from typing import Protocol

class AssignmentTask(Protocol):
    def initial_state(self, batch_size): ...
    def assign(self, spins, known_mask, site, values): ...
    def is_terminal(self, known_mask): ...
```

Currently, Ising is the only task that has been implemented, however this base class allows for 
versatile tasks for the GFlowNet in the future, with seamless integration into the code, including potentially molecule generation. 

You would also need to define molecule_reward.py in rewards/, analagous to `rewards/spin_reward.py`, for example:

```
"""rewards/molecule_reward.py"""

def log_reward(molecules, condition=None):
    # TOD0 : define log reward for molecule generation. 

```

Any Tasks that has a class inside tasks/ and a defined reward function should integrate seamlessly into this code and could be tested with cond_gfn, fno backbones, etc. 

# Implementation Notes

* A context batch is `fields [batch, sites]` and `couplings [batch]`.
* A state is `spins [batch, sites]` and `known_mask [batch, sites]`.
  Unassigned spins are zero; assigned spins are -1 or +1. Task assignment updates
  those tensors in place and rejects reassigning a known site.
* The encoder returns `[batch, 6, sites]`: fields, couplings, partial spins,
  known mask, sine position, and cosine position. Callers must mask hidden spins.
* A backbone receives encoded features and returns `logits [batch, sites, 2]`
  plus `log_normalizer [batch]`. Action 0 means -1; action 1 means +1.
* The policy combines an encoder and backbone. Its adapter selects the current
  site's two logits; both values are legal for this task.
* An ordering function returns the same deterministic permutation of site indices
  for generation and scoring. The implemented order is `0, 1, ..., sites - 1`.
* A log-reward function receives terminal spins and context, returning `[batch]`.

The FNO and MLP retain their original layer names, initialization, input
channels, etc. Their raw state dictionaries are available at `policy.backbone.state_dict()`. 

## Training and comparisons

Defaults retain the original seeds, independent context RNGs, uniform terminal
training examples, parameter-matching search, Adam settings, gradient clipping,
five warmup updates on copied models, alternating execution order, held-out exact
TV/KL evaluation, and sequential sampling benchmark. Generation does not enumerate
states or evaluate rewards. Enumeration is used only for exact evaluation.

With both backbones enabled, they receive identical minibatches. After equal-step
training, the slower model's measured training time defines the common budget.
Each model continues its own replayed stream until reaching that budget. One full
optimizer step may overshoot it; measured times are saved. Set `training.equal_time`
to `false` for equal-step training only. With one model, no extension is needed.

Measured training time includes reward, forward, backward, clipping, and Adam;
it excludes batch creation, warmup, evaluation, and serialization. Separate wall
and exact-evaluation times are saved. Timing values can differ across machines
and this refactor adds small Python coordination costs; it is not FLOP matching.

## Outputs

The delivered `runs/` folder is empty. Each actual run creates a unique folder per
seed with these outputs:

| File or directory | Contents |
|---|---|
| `config.yaml` | Fully resolved configuration |
| `metadata.json` | Software/device information, Git status, timing definition, MLP widths |
| `metrics.jsonl` | Append-only scalar records: step, split, metric, value, elapsed seconds |
| `summary.json` | Flat per-run metrics for collection |
| `comparison.json` | Equal-step/final metrics, per-context metrics, histories, throughput |
| `contexts.json` | Exact training and held-out contexts |
| `checkpoints/` | Per-backbone equal-step and final checkpoints |
| `samples/` | Generated samples and exact distribution CSV for the first held-out context |
| `figures/` | SVG of TV against updates and training time |

Checkpoints contain model, optimizer, minibatch position, RNG states, step, timing,
and configuration. The stream restores its original SHA-256 digest by replaying
the cheap minibatch generator. Low-level restoration functions are provided;
automatic resumption of the full paired comparison is not implemented. Load only
trusted checkpoints because Python RNG state requires pickle-compatible loading.

Evaluate a checkpoint using its saved configuration and original held-out data:

```bash
python scripts/evaluate.py --checkpoint runs/RUN_ID/checkpoints/fno_final.pt
python scripts/collect_results.py
```

Collection writes `runs/summary.csv` and numeric mean/sample-standard-deviation
statistics to `runs/summary.json`. Collect comparable configurations together;
the collector does not group different experiment settings automatically.

## Extensions

This code contains possible extensions for `dynamics/` and `environments/`
and `rewards/molecule_reward.py`, which contain only documented TODO function shells.
Molecule tasks/encoders, random ordering, detailed balance, intermediate state
flows, and stochastic balance also remain TODOs. In the future, stochastic-environment policy
or transition implementation could be easily added. 
