"""An encoder returns backbone inputs without choosing actions."""
from typing import Protocol

class Encoder(Protocol):
    def __call__(self, fields, couplings, partial_spins, known_mask): ...
