"""The channels shared by the FNO and conditional MLP."""
import math
import torch

def input_features(fields, couplings, partial_spins, known_mask):
    """
    Return [batch, 6, sites]
    """
    batch_size, num_sites = fields.shape
    position = torch.arange(num_sites, device=fields.device) * (2 * math.pi / num_sites)
    return torch.stack([ fields, couplings[:, None].expand_as(fields), partial_spins, known_mask, position.sin().expand(batch_size, -1),  position.cos().expand(batch_size, -1), ], dim=1)

def input_features_with_grid_size(fields, couplings, partial_spins, known_mask):
    features = input_features(fields,couplings,partial_spins,known_mask)
    num_sites = fields.shape[-1]
    grid_size = math.isqrt(num_sites)

    if grid_size * grid_size != num_sites:
        raise ValueError("Not a square lattice. ")

    size_channel = fields.new_full((fields.shape[0], 1, num_sites), math.log(grid_size))

    return torch.cat([features, size_channel], dim=1)