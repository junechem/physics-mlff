"""The network that supplies the volume ratio v of every atom, the learned input of the dispersion term."""

import math

import torch
from torch import nn

from .networks import MoleculeNetwork


class VolumeNetwork(MoleculeNetwork):
    """v = v_element * exp(correction), where the correction comes from a small message-passing network.

    ``layers`` = 0 leaves one value per element, the baseline the network has to beat.
    """

    def __init__(self, channels=64, layers=3, n_basis=12, cutoff=5.0, c8=1.0, learn_c8=False):
        super().__init__(channels, layers, n_basis, cutoff)
        self.log_element = nn.Parameter(torch.full((9,), math.log(0.8)))
        self.log_damping = nn.Parameter(torch.tensor(math.log(0.7)))
        self.c8 = nn.Parameter(torch.tensor(float(c8)), requires_grad=learn_c8)
        self.readout = nn.Sequential(nn.Linear(channels, channels), nn.SiLU(), nn.Linear(channels, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    @property
    def damping(self):
        return self.log_damping.exp()

    def correction(self, positions, numbers, inside):
        """ln(v / v_element) of every atom."""
        if not len(self.radial):
            return positions.new_zeros(len(numbers))
        return self.readout(self.features(positions, numbers, inside)).squeeze(1)

    def forward(self, positions, numbers, inside):
        """Volume ratio of every atom and its correction to the element's value."""
        correction = self.correction(positions, numbers, inside)
        return torch.exp(self.log_element[numbers] + correction), correction
