"""The explicit long-range energy terms (docs/DESIGN.md, section 2), for isolated clusters.

Every function is plain differentiable PyTorch, so forces follow from autograd, including the part that
comes from charges and C6 coefficients changing with geometry. Units: eV, angstrom, e.
"""

import math

import torch

from .units import BOHR, COULOMB, HARTREE

# Free-atom C6 (hartree bohr^6) and van der Waals radii (bohr): Tkatchenko and Scheffler,
# Phys. Rev. Lett. 102, 073005 (2009). Third value: sqrt(Q) (bohr) of the C8 recipe of Grimme et al.,
# J. Chem. Phys. 132, 154104 (2010), C8_ij = 3 C6_ij sqrt(Q_i Q_j). Indexed by atomic number.
_FREE_ATOM = {
    1: (6.50, 3.10, 2.00734898),
    6: (46.6, 3.59, 3.10492822),
    7: (24.2, 3.34, 2.71175247),
    8: (15.6, 3.19, 2.59361680),
}
_TABLE = torch.full((9, 3), math.nan, dtype=torch.float64)
for _z, _values in _FREE_ATOM.items():
    _TABLE[_z] = torch.tensor(_values, dtype=torch.float64)
_TABLE *= torch.tensor([HARTREE * BOHR**6, BOHR, BOHR], dtype=torch.float64)


def free_atom(numbers):
    """Free-atom C6 (eV angstrom^6), radius (angstrom) and sqrt(Q) (angstrom) of each atom."""
    numbers = torch.as_tensor(numbers).long()
    values = _TABLE.to(numbers.device)[numbers]
    if values.isnan().any():
        raise ValueError("dispersion is parametrized for H, C, N and O only")
    return values.unbind(1)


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


def coulomb_pairs(positions, charges, pairs, sigma=1.0):
    """Coulomb energy of every pair of Gaussian charges of width ``sigma``; point charges at long range."""
    i, j = pairs
    r = (positions[i] - positions[j]).norm(dim=1)
    return COULOMB * charges[i] * charges[j] * torch.erf(r / (math.sqrt(2) * sigma)) / r


def coulomb(positions, charges, pairs, sigma=1.0):
    """Total Coulomb energy; arguments as in ``coulomb_pairs``."""
    return coulomb_pairs(positions, charges, pairs, sigma).sum()


def polarization_cost(induced_increments, stiffness):
    """Energy spent on moving charge along the bonds, k/2 (delta b)^2 summed over bonds."""
    return 0.5 * (stiffness * induced_increments**2).sum()


def dispersion_pairs(positions, numbers, volume_ratio, pairs, scale=1.0, damping=0.7, c8=1.0):
    """Damped dispersion energy of every pair, - C6_ij / (r^6 + r0_ij^6) - C8_ij / (r^8 + r0_ij^8).

    ``volume_ratio`` v is the one learned number per atom. It sets the strength, C6 = C6_free v^2, and all
    lengths, which grow as v^(1/3): the damping radius and the sqrt(Q) that gives C8 from C6. Both
    coefficients of a pair are products of atomic values, which keeps the term compatible with an Ewald sum
    in periodic systems. ``c8`` = 0 leaves out the second part.
    """
    c6_free, r_free, q_free = (t.to(positions) for t in free_atom(numbers))
    length = volume_ratio ** (1 / 3)
    root_c6 = torch.sqrt(scale * c6_free) * volume_ratio
    radius, root_q = damping * r_free * length, q_free * length
    i, j = pairs
    r2 = (positions[i] - positions[j]).square().sum(dim=1)
    r02 = (radius[i] + radius[j]).square()
    c6 = root_c6[i] * root_c6[j]
    return -c6 * (1 / (r2**3 + r02**3) + 3 * c8 * root_q[i] * root_q[j] / (r2**4 + r02**4))


def dispersion(*args, **kwargs):
    """Total damped dispersion energy; arguments as in ``dispersion_pairs``."""
    return dispersion_pairs(*args, **kwargs).sum()
