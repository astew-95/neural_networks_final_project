"""
Padding adapter for shared-size FFN GFlowNets.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F
from cond_gfn.models.ffn import FFN
from cond_gfn.models.conditional_ffn import ConditionalMLP


def pad_grid_features(features, max_grid_size, conditional):
    """Return top-left padded features [B, C, max_grid_size**2] and physical side length."""
    batch_size, _, num_sites = features.shape
    grid_size = math.isqrt(num_sites)
    if grid_size ** 2 != num_sites or grid_size > max_grid_size:
        raise ValueError("Input must be a square lattice fitting the padding canvas.")

    valid_mask = features.new_ones((batch_size, 1, num_sites))
    size_channel = features.new_full((batch_size, 1, num_sites), math.log(grid_size))
    physical_features = features[:, :6] if conditional else features[:, 2:4]
    packed = torch.cat([physical_features, valid_mask, size_channel], dim=1)
    packed = packed.reshape(batch_size, packed.shape[1], grid_size, grid_size)
    padded = F.pad(packed, (0, max_grid_size - grid_size, 0, max_grid_size - grid_size))
    return padded.flatten(2), grid_size


class PaddedFFN(nn.Module):
    def __init__(self, max_grid_size, conditional=False, hidden_width=128, second_width=128):
        super().__init__()
        self.max_grid_size = max_grid_size
        self.conditional = conditional
        max_sites = max_grid_size ** 2
        channels = 8 if conditional else 4
        constructor = ConditionalMLP if conditional else FFN
        self.network = constructor(max_sites, hidden_width=hidden_width, second_width=second_width)
        self.network.backbone[0] = nn.Linear(channels * max_sites, hidden_width)

        if not conditional:
            del self.network.log_z
            self.network.partition = nn.Linear(second_width, 1)

    def forward(self, features):
        padded, grid_size = pad_grid_features(features, self.max_grid_size, self.conditional)
        batch_size = features.shape[0]
        hidden = self.network.backbone(padded.flatten(1))
        canvas_logits = self.network.policy(hidden).reshape(batch_size, self.max_grid_size, self.max_grid_size, 2)
        logits = canvas_logits[:, :grid_size, :grid_size, :].reshape(batch_size, grid_size ** 2, 2)
        correction = self.network.partition(hidden).squeeze(-1)
        log_z = grid_size ** 2 * (math.log(2) + correction)
        return logits, log_z
