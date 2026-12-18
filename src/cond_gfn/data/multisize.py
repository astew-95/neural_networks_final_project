"""
This function helps us manage Batch sizes for the multi grid training. Each batch contains only one grid size. 

Each shuffled cycle visits every training size once. For example:
First cycle:  5x5, 3x3, 10x10
Second cycle: 3x3, 10x10, 5x5

Each call to next() returns the same (spins, conditions) structure as BatchStream, so training_step() can consume it unchanged. 

The checkpoint methods reproduce the schedule and batches by replaying the stream, following your existing approach
"""
import hashlib
import torch
from cond_gfn.data.examples import BatchStream, sample_spins_uniform

class MultiSizeBatchStream:
    def __init__(self, seed, conditions_by_size, batch_size):
        if not conditions_by_size:
            raise ValueError("Training conditions must contain at least one grid size.")
        self.seed = seed
        self.conditions_by_size = conditions_by_size
        self.batch_size = batch_size
        self.grid_sizes = sorted(conditions_by_size)
        self.generator = torch.Generator().manual_seed(seed)
        self.streams = {}
        for grid_size in self.grid_sizes:
            conditions = conditions_by_size[grid_size]
            if conditions["fields"].shape[-1] != grid_size ** 2:
                raise ValueError(f"Condition shape does not match grid size {grid_size}.")
            self.streams[grid_size] = BatchStream(seed + 1009 * grid_size, conditions, batch_size, sample_spins_uniform)
        self.schedule = []
        self.last_grid_size = None
        self.batches_seen = 0
        self.digest = hashlib.sha256()

    def next(self):
        if not self.schedule:
            indices = torch.randperm(len(self.grid_sizes), generator=self.generator).tolist()
            self.schedule = [self.grid_sizes[index] for index in indices]

        grid_size = self.schedule.pop()
        batch = self.streams[grid_size].next()
        self.last_grid_size = grid_size
        self.batches_seen += 1
        self.digest.update(f"{grid_size}:".encode())
        self.digest.update(self.streams[grid_size].digest.hexdigest().encode())
        return batch

    def state_dict(self):
        return { "seed": self.seed, "grid_sizes": self.grid_sizes,  "batch_size": self.batch_size,"batches_seen": self.batches_seen,"digest": self.digest.hexdigest(), }

    def load_state_dict(self, state):
        conditions_by_size = self.conditions_by_size
        self.__init__(state["seed"], conditions_by_size, state["batch_size"])
        for _ in range(state["batches_seen"]):
            self.next()
        if self.digest.hexdigest() != state["digest"]:
            raise ValueError("Checkpoint batch stream could not be reproduced.")