"""
Reproducible training batches.

Note: 

- Off-policy: training scores random configurations from 
- On-policy: training replaces them with configurations sampled from the model.

"""
import torch
from cond_gfn.gfn.sampling import sample

def sample_spins(policy, conditions, generator, *, task, order):
    return sample( policy,  conditions["fields"], conditions["couplings"],generator, task, order,)

def sample_spins_uniform(conditions, generator):
    """
    For off-policy training. Generates each spin uniformly from {-1,+1}.
    """
    fields = conditions["fields"]
    bits = torch.randint(2, fields.shape, generator=generator)
    return (bits.float() * 2 - 1).to(fields.device)

def all_configurations(sites, device="cpu"):
    """
    Return all 2**sites binary spin assignments during evaluation only.
    """
    bits = (torch.arange(2**sites, device=device)[:, None]
            >> torch.arange(sites, device=device)) & 1
    return bits.float() * 2 - 1

class BatchStream:
    """
    Generate reproducible mini batches containing only one condition each. 
    """
    def __init__(self, seed, conditions, batch_size, sample_examples):
        lengths = {len(values) for values in conditions.values()}
        self.seed = seed
        self.generator = torch.Generator().manual_seed(seed)
        self.conditions = conditions
        self.num_conditions = next(iter(lengths))
        self.batch_size = batch_size
        self.sample_examples = sample_examples # Sample examples includes spin configurations for the selected conditions
        self.batches_seen = 0  # Count how many batches

    def next(self):  # Create the next training batch.
        indices = torch.randint(self.num_conditions, (self.batch_size,), generator=self.generator)  # Randomly select condition indices, allowing repeats.
        conditions = {name: values[indices.to(values.device)] for name, values in self.conditions.items()}  # Select matching entries from every condition tensor.
        examples = self.sample_examples(conditions, self.generator)  # Generate complete spin configurations for the selected conditions
        self.batches_seen += 1  # Count how many batches
        return examples, conditions  # Return the examples and their conditions.

    def state_dict(self):
        return {"seed": self.seed, "batches_seen": self.batches_seen}

    def load_state_dict(self, state):
        self.seed = state["seed"]
        self.generator.manual_seed(self.seed)
        self.batches_seen = 0
        for _ in range(state["batches_seen"]):
            self.next()