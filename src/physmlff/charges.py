"""The network that supplies the gas-phase bond increments, and the multipoles that its charges produce."""

import torch
from torch import nn

from .networks import MoleculeNetwork, radial_basis
from .terms import charges_from_increments


class IncrementNetwork(MoleculeNetwork):
    """One increment per bond, b_ij = g(h_i, h_j, r_ij) - g(h_j, h_i, r_ij).

    The difference makes the increment change sign with the direction of the bond, so the order in which a
    bond is written does not matter, and equivalent atoms have exactly zero between them.
    """

    def __init__(self, channels=64, layers=3, n_basis=12, cutoff=5.0):
        super().__init__(channels, layers, n_basis, cutoff)
        self.bond = nn.Sequential(
            nn.Linear(2 * channels + n_basis, channels), nn.SiLU(), nn.Linear(channels, 1, bias=False)
        )

    def increments(self, positions, numbers, inside, bonds):
        """Increment of every bond (n_bonds, 2), in elementary charges."""
        h = self.features(positions, numbers, inside)
        i, j = bonds.unbind(1)
        basis, _ = radial_basis((positions[i] - positions[j]).norm(dim=1), self.cutoff, self.n_basis)
        forward, back = torch.cat([h[i], h[j], basis], 1), torch.cat([h[j], h[i], basis], 1)
        return (self.bond(forward) - self.bond(back)).squeeze(1)

    def forward(self, positions, numbers, inside, bonds):
        """Charges of all atoms, and the increments they are made of."""
        b = self.increments(positions, numbers, inside, bonds)
        return charges_from_increments(b, bonds, len(numbers)), b


def multipoles(positions, charges, owner, n_molecules):
    """Dipole (n, 3) and traceless quadrupole (n, 3, 3) of every molecule, about the origin.

    The quadrupole is the sum of q (x x - r^2 / 3). The trace is left out because point charges on the
    nuclei cannot reproduce it and it does not contribute to the field outside the molecule.
    """
    dipole = positions.new_zeros(n_molecules, 3).index_add(0, owner, charges[:, None] * positions)
    second = charges[:, None, None] * positions[:, :, None] * positions[:, None, :]
    return dipole, traceless(positions.new_zeros(n_molecules, 3, 3).index_add(0, owner, second))


def traceless(tensor):
    """A symmetric 3 x 3 tensor (or a stack of them) without its trace."""
    trace = tensor.diagonal(dim1=-2, dim2=-1).mean(-1)
    return tensor - trace[..., None, None] * torch.eye(3, dtype=tensor.dtype, device=tensor.device)
