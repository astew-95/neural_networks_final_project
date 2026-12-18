"""
A simple Spin Assignment Class. 
State is (spins, known_mask), both with [batch, sites].
"""
import torch

class SpinAssignment:
    def __init__(self, num_sites):
        self.num_sites = num_sites

    def initial_state(self, batch_size, device="cpu"):
        spins = torch.zeros(batch_size, self.num_sites, device=device)
        return spins, torch.zeros_like(spins)

    def assign(self, spins, known_mask, site, values):
        """
        Assign one selected site in place. 
        Values must be -1 or +1. 0s are for unassigned spins. 
        """
        if not bool(((values == -1) | (values == 1)).all()):
            raise ValueError("Spin values must be -1 or +1.")
        spins[:, site] = values
        known_mask[:, site] = 1
        return spins, known_mask

    def is_terminal(self, known_mask):
        return known_mask.bool().all(-1)
