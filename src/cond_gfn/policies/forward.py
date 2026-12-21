"""Adapt encoded backbone outputs to the selected site's value distribution."""
from torch import nn
from torch.distributions import Categorical


class ForwardPolicy(nn.Module):
    def __init__(self, backbone, encoder):
        super().__init__()
        self.backbone, self.encoder = backbone, encoder

    def forward(self, fields, couplings, partial_spins, known_mask):
        return self.backbone(self.encoder(fields, couplings, partial_spins, known_mask))

    def value_distribution(self, fields, couplings, partial_spins, known_mask, site):
        logits, x = self(fields, couplings, partial_spins, known_mask)
        return Categorical(logits=logits[:, site])
