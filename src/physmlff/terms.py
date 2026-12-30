"""The explicit long-range energy terms (docs/DESIGN.md, section 2), for isolated clusters.

Every function is plain differentiable PyTorch, so forces follow from autograd, including the part that
comes from charges and C6 coefficients changing with geometry. Units: eV, angstrom, e.
"""

import math

import torch

from .units import BOHR, COULOMB, HARTREE

# Free-atom C6 (hartree bohr^6) and van der Waals radii (bohr): Tkatchenko and Scheffler,
# Phys. Rev. Lett. 102, 073005 (2009). Indexed by atomic number.
_FREE_ATOM = {1: (6.50, 3.10), 6: (46.6, 3.59), 7: (24.2, 3.34), 8: (15.6, 3.19)}


def free_atom(numbers):
    """Free-atom C6 (eV angstrom^6) and radius (angstrom) of each atom."""
    values = torch.tensor([_FREE_ATOM[int(z)] for z in numbers], dtype=torch.float64)
    return values[:, 0] * HARTREE * BOHR**6, values[:, 1] * BOHR


def charges_from_increments(increments, bonds, n_atoms):
    """Atomic charges from one increment per bond: bond (i, j) moves charge b from atom i to atom j.

    Every bonded molecule is exactly neutral, whatever the increments are.
    """
    q = torch.zeros(n_atoms, dtype=increments.dtype, device=increments.device)
    return q.index_add(0, bonds[:, 1], increments).index_add(0, bonds[:, 0], -increments)


def intermolecular_pairs(molecule):
    """All atom pairs (i < j) that belong to different molecules."""
    i, j = torch.triu_indices(len(molecule), len(molecule), 1, device=molecule.device)
    keep = molecule[i] != molecule[j]
    return i[keep], j[keep]


def coulomb(positions, charges, pairs, sigma=1.0):
    """Coulomb energy of Gaussian charges of width ``sigma``; the point-charge value at long range."""
    i, j = pairs
    r = (positions[i] - positions[j]).norm(dim=1)
    return COULOMB * (charges[i] * charges[j] * torch.erf(r / (math.sqrt(2) * sigma)) / r).sum()


def polarization_cost(induced_increments, stiffness):
    """Energy spent on moving charge along the bonds, k/2 (delta b)^2 summed over bonds."""
    return 0.5 * (stiffness * induced_increments**2).sum()


def dispersion(positions, numbers, volume_ratio, pairs, scale=1.0, damping=0.925):
    """Damped dispersion, - C6_ij / (r^6 + r0_ij^6).

    ``volume_ratio`` v is the one learned number per atom. It sets both the strength, C6 = C6_free v^2,
    and the damping radius, R = R_free v^(1/3). C6_ij is the geometric mean, which keeps the term
    compatible with an Ewald sum in periodic systems.
    """
    c6_free, r_free = (t.to(positions) for t in free_atom(numbers))
    root_c6 = torch.sqrt(scale * c6_free) * volume_ratio
    radius = damping * r_free * volume_ratio ** (1 / 3)
    i, j = pairs
    r6 = (positions[i] - positions[j]).square().sum(dim=1) ** 3
    return -(root_c6[i] * root_c6[j] / (r6 + (radius[i] + radius[j]) ** 6)).sum()
