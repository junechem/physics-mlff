"""The network that supplies the volume ratio v of every atom, the only learned input of the dispersion term.

It sees one molecule at a time: elements and the distances between atoms of the same molecule.
"""

import math

import torch
from torch import nn


def radial_basis(r, cutoff, n):
    """Bessel functions of the distance, and the smooth switch that multiplies every message.

    The switch reaches zero with zero slope at ``cutoff``. It has to act on the message and not on the input
    of the radial network, whose output does not vanish for zero input.
    """
    k = torch.arange(1, n + 1, device=r.device, dtype=r.dtype) * math.pi / cutoff
    envelope = 0.5 * (torch.cos(math.pi * r / cutoff) + 1)
    return torch.sin(r[:, None] * k) / r[:, None], envelope[:, None]


class VolumeNetwork(nn.Module):
    """v = v_element * exp(correction), where the correction comes from a small message-passing network.

    ``layers`` = 0 leaves one value per element, the baseline the network has to beat.
    """

    def __init__(self, channels=64, layers=3, n_basis=12, cutoff=5.0, c8=1.0, learn_c8=False):
        super().__init__()
        self.cutoff, self.n_basis = cutoff, n_basis
        self.log_element = nn.Parameter(torch.full((9,), math.log(0.8)))
        self.log_damping = nn.Parameter(torch.tensor(math.log(0.7)))
        self.c8 = nn.Parameter(torch.tensor(float(c8)), requires_grad=learn_c8)
        self.embedding = nn.Embedding(9, channels)
        self.radial = nn.ModuleList(
            nn.Sequential(nn.Linear(n_basis, channels), nn.SiLU(), nn.Linear(channels, channels, bias=False))
            for _ in range(layers)
        )
        self.sender = nn.ModuleList(nn.Linear(channels, channels) for _ in range(layers))
        self.update = nn.ModuleList(
            nn.Sequential(nn.Linear(2 * channels, channels), nn.SiLU(), nn.Linear(channels, channels))
            for _ in range(layers)
        )
        self.readout = nn.Sequential(nn.Linear(channels, channels), nn.SiLU(), nn.Linear(channels, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    @property
    def damping(self):
        return self.log_damping.exp()

    def features(self, positions, numbers, inside):
        """Description of every atom. ``inside``: pairs (i < j) of atoms of the same molecule."""
        i, j = inside
        r = (positions[i] - positions[j]).norm(dim=1)
        near = r < self.cutoff
        i, j = i[near], j[near]
        basis, switch = radial_basis(r[near], self.cutoff, self.n_basis)
        to, source = torch.cat([i, j]), torch.cat([j, i])
        h = self.embedding(numbers)
        for radial, sender, update in zip(self.radial, self.sender, self.update, strict=True):
            message = sender(h)[source] * (switch * radial(basis)).repeat(2, 1)
            h = h + update(torch.cat([h, torch.zeros_like(h).index_add(0, to, message)], dim=1))
        return h

    def correction(self, positions, numbers, inside):
        """ln(v / v_element) of every atom."""
        if not len(self.radial):
            return positions.new_zeros(len(numbers))
        return self.readout(self.features(positions, numbers, inside)).squeeze(1)

    def forward(self, positions, numbers, inside):
        """Volume ratio of every atom and its correction to the element's value."""
        correction = self.correction(positions, numbers, inside)
        return torch.exp(self.log_element[numbers] + correction), correction
