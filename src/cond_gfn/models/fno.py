"""Original Fourier backbone, now accepting encoded features only."""
import math
import torch
from torch import nn
from torch.nn import functional as functional
from cond_gfn.models.heads import partition_head, site_policy_head


class SpectralConv1d(nn.Module):
    """
    Fourier convolution with learned mixing at each mode.
    """
    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        self.weight = nn.Parameter(torch.randn(width, width, modes, 2) * (0.2 / width**0.5))

    def forward(self, features):
        spectrum = torch.fft.rfft(features, dim=-1, norm="ortho")
        mode_count = min(self.modes, spectrum.shape[-1])
        output = torch.zeros_like(spectrum)
        weights = torch.view_as_complex(self.weight.contiguous())
        output[..., :mode_count] = torch.einsum("bim,iom->bom", spectrum[..., :mode_count], weights[..., :mode_count])
        return torch.fft.irfft(output, n=features.shape[-1], dim=-1, norm="ortho")


class FNO(nn.Module):
    """
    [batch, 6, sites] -> (logits [batch, sites, 2], log_z [batch]).
    """
    def __init__(self, width=24, modes=4, layers=2, in_channels=6, log_z_per_site=False, ):     
        super().__init__() 
        self.log_z_per_site = log_z_per_site    # added for grid size normalization, not used in the original timed comparison.  
        self.lift = nn.Conv1d(in_channels, width, 1)    
        self.spectral = nn.ModuleList([SpectralConv1d(width, modes) for _ in range(layers)])
        self.local = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(layers)])
        self.policy = site_policy_head(width)
        self.partition = partition_head(width)

    def forward(self, features):
        hidden = self.lift(features)
        for spectral, local in zip(self.spectral, self.local):
            hidden = functional.gelu(spectral(hidden) + local(hidden))
        logits = self.policy(hidden).transpose(1, 2)
        num_sites = features.shape[-1]
        correction = self.partition(hidden.mean(-1)).squeeze(-1)

        if self.log_z_per_site:
            log_z = num_sites * (math.log(2) + correction)
        else:
            log_z = num_sites * math.log(2) + correction
        return logits, log_z
