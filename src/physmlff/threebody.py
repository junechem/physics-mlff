"""Three-body (Axilrod-Teller-Muto) dispersion between atoms of three different molecules, for simulations only.

Neither the cluster labels (the VV10 part of wB97M-V is pairwise in the density) nor dimers contain this energy. It is
therefore never subtracted from training data: the network would learn its negative. Triples with two atoms in the same
molecule are left out, because CCSD(T) dimers contain them.

For one triple E = C9 (1 + 3 cos a cos b cos c) / (r_ij r_jk r_ki)^3 with C9 = sqrt(C6_i C6_j C6_k) in atomic units (the
rule of D3; Grimme et al., J. Chem. Phys. 132, 154104 (2010)). With the dipole tensors T = (3 rr/r^2 - 1) / r^3 this is
-C9/3 trace(T_ij T_jk T_ki), so the sum over all triples is one matrix product. Every pair is damped like the two-body
term, r^6 / (r^6 + r0^6), and switched off smoothly over the last angstrom before the cutoff.
"""

import torch

from .terms import free_atom
from .units import BOHR, HARTREE


def pair_matrix(positions, numbers, volume_ratio, molecule, damping, box=None, cutoff=None, switch=1.0):
    """The matrix M, 3 rows and columns per atom, whose trace(M^3) holds all triples; zero within a molecule."""
    c6_free, r_free, _ = (t.to(positions) for t in free_atom(numbers))
    # Each atom appears in two of the three pairs of a triple, so a pair carries the fourth root of its C6 values.
    weight = (c6_free / (HARTREE * BOHR**6)).pow(0.25) * volume_ratio.sqrt() * BOHR**1.5
    radius = damping * r_free * volume_ratio ** (1 / 3)
    shift = positions[:, None] - positions[None]
    if box is not None:
        shift = shift - box * torch.round(shift.detach() / box)
    other = molecule[:, None] != molecule[None]
    r2 = torch.where(other, shift.square().sum(2), 1.0)
    r = r2.sqrt()
    strength = weight[:, None] * weight[None] * r2.pow(1.5) / (r2**3 + (radius[:, None] + radius[None]) ** 6)
    if cutoff is not None:
        x = ((r - cutoff + switch) / switch).clamp(0, 1)
        strength = strength * (1 - x**3 * (10 - 15 * x + 6 * x**2))
    strength = strength * other
    unit = shift / r[:, :, None]
    tensor = 3 * unit[:, :, :, None] * unit[:, :, None, :] - torch.eye(3, dtype=r.dtype, device=r.device)
    n = len(positions)
    return (strength[:, :, None, None] * tensor).permute(0, 2, 1, 3).reshape(3 * n, 3 * n)


def three_body(positions, numbers, volume_ratio, molecule, damping, box=None, cutoff=None):
    """Energy (eV) of all triples of atoms in three different molecules.

    In a periodic box the cutoff must not exceed a third of the box, otherwise the nearest images of three atoms need
    not form a triangle.
    """
    if box is not None and (cutoff is None or cutoff > float(box.min()) / 3):
        raise ValueError("a periodic box needs a cutoff of at most a third of its length")
    m = pair_matrix(positions, numbers, volume_ratio, molecule, damping, box, cutoff)
    with torch.no_grad():
        square = m @ m
        energy = -HARTREE / 18 * (square * m).double().sum()
    # The gradient of trace(M^3) is 3 M^2, so the product need not be differentiated. The added term is zero.
    same_gradient = -HARTREE / 6 * (square * m).double().sum()
    return energy + (same_gradient - same_gradient.detach())
