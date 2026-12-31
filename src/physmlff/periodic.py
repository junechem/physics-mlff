"""The explicit terms in a periodic rectangular box, without a cutoff for charges, dipoles and r^-6 dispersion.

Coulomb: all charges are smeared (terms.coulomb), and the interaction of such charges is smooth enough to be
summed in reciprocal space alone. The sum contains every pair, so atoms of the same molecule and the atom
itself are subtracted. The boundary far away is a conductor ("tin foil"), the usual choice.

Dispersion: pairs up to a cutoff exactly as in clusters; beyond it, r^-6 by an Ewald sum, which needs no
assumption of a uniform liquid, and r^-8 by its average (a few percent of an already small remainder).
"""

import math

import torch
from torch import nn

from .induction import Interaction
from .terms import dispersion_pairs, free_atom
from .threebody import three_body
from .units import COULOMB


def reciprocal_vectors(box, largest):
    """Half of the reciprocal vectors up to length ``largest``, without zero. k and -k are equivalent."""
    n = torch.floor(largest * box / (2 * math.pi)).long()
    axes = [torch.arange(-int(m), int(m) + 1, device=box.device) for m in n]
    grid = torch.cartesian_prod(*axes)
    a, b, c = grid.unbind(1)
    grid = grid[(a > 0) | ((a == 0) & ((b > 0) | ((b == 0) & (c > 0))))]
    k = 2 * math.pi * grid / box
    return k[k.square().sum(1) < largest**2]


class PeriodicInteraction:
    """Potential and field of smeared charges and dipoles of all other molecules and all periodic images."""

    def __init__(self, positions, box, inside, largest=4.5, sigma=1.0):
        self.k = reciprocal_vectors(box, largest).to(positions)
        k2 = self.k.square().sum(1)
        # The factor 2 counts -k.
        self.weight = 2 * 4 * math.pi / box.prod() * torch.exp(-k2 * sigma**2 / 2) / k2
        phase = positions @ self.k.T
        self.cos, self.sin = phase.cos(), phase.sin()
        self.same = Interaction(positions, inside, sigma)
        a = 1 / (math.sqrt(2) * sigma)
        self.self_charge = 2 * a / math.sqrt(math.pi)
        self.self_dipole = 4 * a**3 / (3 * math.sqrt(math.pi))

    def _structure(self, charges, dipoles):
        """Real and imaginary part of the sum of (q + i k.p) exp(i k.r)."""
        real, imaginary = charges @ self.cos, charges @ self.sin
        if dipoles is not None:
            along = dipoles @ self.k.T
            real, imaginary = real - (along * self.sin).sum(0), imaginary + (along * self.cos).sum(0)
        return real, imaginary

    def potential(self, charges, dipoles=None):
        real, imaginary = self._structure(charges, dipoles)
        total = self.cos @ (self.weight * real) + self.sin @ (self.weight * imaginary)
        return COULOMB * (total - self.self_charge * charges) - self.same.potential(charges, dipoles)

    def field(self, charges, dipoles=None):
        real, imaginary = self._structure(charges, dipoles)
        weighted = self.weight[:, None] * self.k
        total = self.sin @ (weighted * real[:, None]) - self.cos @ (weighted * imaginary[:, None])
        if dipoles is not None:
            total = total + self.self_dipole * dipoles
        return COULOMB * total - self.same.field(charges, dipoles)

    def energy(self, charges, dipoles):
        """Half the interaction of charges and dipoles with the potential and field of all others."""
        real, imaginary = self._structure(charges, dipoles)
        total = (self.weight * (real.square() + imaginary.square())).double().sum()
        total = total - self.self_charge * charges.square().double().sum()
        total = total - self.self_dipole * dipoles.square().double().sum()
        same = (charges * self.same.potential(charges, dipoles)).double().sum()
        same = same - (dipoles * self.same.field(charges, dipoles)).double().sum()
        return 0.5 * (COULOMB * total - same)


def dispersion_ewald(positions, numbers, volume_ratio, box, inside, molecule, damping, c8, cutoff, beta=0.35):
    """Damped dispersion energy between molecules in a periodic box (see the top of the file)."""
    c6_free, _, q_free = (t.to(positions) for t in free_atom(numbers))
    root = torch.sqrt(c6_free) * volume_ratio
    with torch.no_grad():
        shift = positions[:, None] - positions[None]
        image = torch.round(shift / box)
        near = (shift - box * image).square().sum(2) < cutoff**2
        near &= torch.ones_like(near).triu(1) & (molecule[:, None] != molecule[None])
        i, j = near.nonzero(as_tuple=True)
        image = image[i, j] * box
    # Pairs within the cutoff: the full damped energy, minus the part that the reciprocal sum contains.
    r = positions[i] - positions[j] - image
    r2 = r.square().sum(1)
    placed = torch.cat([r, torch.zeros_like(r)])
    twice, first = torch.cat([i, j]), torch.arange(len(i), device=i.device)
    pair = dispersion_pairs(
        placed, numbers[twice], volume_ratio[twice], (first, first + len(i)), damping=damping, c8=c8
    )
    three = torch.full((), 3.0, dtype=r2.dtype, device=r2.device)

    def smooth(squared):
        """The part of 1/r^6 that is summed in reciprocal space."""
        return torch.special.gammainc(three, beta**2 * squared) / squared**3

    energy = (pair + root[i] * root[j] * smooth(r2)).double().sum()
    a, b = inside
    r2 = (positions[a] - positions[b]).square().sum(1)
    energy = energy + (root[a] * root[b] * smooth(r2)).double().sum()
    energy = energy + beta**6 / 12 * root.square().double().sum()
    k = reciprocal_vectors(box, 6 * beta).to(positions)
    phase, x = positions @ k.T, k.square().sum(1).sqrt() / (2 * beta)
    shape = (1 - 2 * x**2) * torch.exp(-(x**2)) + 2 * x**3 * math.sqrt(math.pi) * torch.erfc(x)
    squares = (root @ phase.cos()).square() + (root @ phase.sin()).square()
    total = 2 * (shape * squares).double().sum() + root.double().sum().square()
    energy = energy - math.pi**1.5 * beta**3 / (6 * box.prod()) * total
    eighth = 3 * c8 * (root * q_free * volume_ratio ** (1 / 3)).double().sum().square()
    return energy - 2 * math.pi / box.prod() * eighth / (5 * cutoff**5)


class PeriodicLongRange(nn.Module):
    """The terms of ``LongRange`` for one liquid box with a fixed list of molecules.

    Positions must be given with whole molecules (not cut at the boundary). ``three_body`` adds the dispersion of three
    molecules, which is for simulations only (threebody.py): a cutoff (angstrom) and the energy of all triples beyond it
    times the square of the volume (eV angstrom^6). That remainder is taken as an average that scales as 1/V^2.
    """

    def __init__(self, long_range, numbers, molecule, bonds, cutoff=10.0, largest=4.5, iterations=4, three_body=None):
        super().__init__()
        self.three_body = three_body
        self.terms, self.cutoff, self.largest = long_range, cutoff, largest
        self.iterations = iterations
        if not long_range.induction.atomic_dipoles:
            raise ValueError("written for the form with atomic dipoles")
        order = torch.arange(len(numbers), device=numbers.device)
        i, j = torch.nonzero(molecule[:, None] == molecule[None], as_tuple=True)
        self.numbers, self.molecule, self.bonds = numbers, molecule, bonds
        self.inside = (i[order[i] < order[j]], j[order[i] < order[j]])

    def forward(self, positions, box):
        """Dictionary of energies (eV); ``electrostatic`` is Coulomb and induction together."""
        if self.cutoff > box.min() / 2:
            raise ValueError("the box is smaller than twice the cutoff")
        induction, volumes = self.terms.induction, self.terms.volumes
        gas = induction.gas_phase(positions, self.numbers, self.inside, self.bonds)
        _, b, s, alpha = gas
        interaction = PeriodicInteraction(positions, box, self.inside, self.largest)
        with torch.no_grad():
            out = induction.respond(gas, positions, self.bonds, interaction, iterations=self.iterations)
            i, j = self.bonds.unbind(1)
            total = interaction.potential(out.charges + out.induced_charges, out.dipoles)
            db = s * (total[i] - total[j])
            p = alpha[:, None] * interaction.field(out.charges + out.induced_charges, out.dipoles)
        # The energy is at its minimum in db and p, so forces need no derivative of them.
        moved = b + db
        q = torch.zeros_like(positions[:, 0]).index_add(0, j, moved).index_add(0, i, -moved)
        cost = 0.5 * (db.square() / s).double().sum() + 0.5 * (p.square().sum(1) / alpha).double().sum()
        volume, _ = volumes(positions, self.numbers, self.inside)
        parts = {
            "electrostatic": interaction.energy(q, p) + cost,
            "dispersion": dispersion_ewald(
                positions,
                self.numbers,
                volume,
                box,
                self.inside,
                self.molecule,
                volumes.damping,
                volumes.c8,
                self.cutoff,
            ),
        }
        if self.three_body is not None:
            cutoff, beyond = self.three_body
            energy = three_body(positions, self.numbers, volume, self.molecule, volumes.damping, box, cutoff)
            parts["three_body"] = energy + beyond / box.double().prod() ** 2
        return parts

    def energy_and_forces(self, positions, box):
        """Total energy, forces, and the separate energies."""
        x = positions.detach().requires_grad_()
        with torch.enable_grad():
            parts = self(x, box)
            energy = sum(parts.values())
        return energy.detach(), -torch.autograd.grad(energy, x)[0], {k: v.detach() for k, v in parts.items()}
