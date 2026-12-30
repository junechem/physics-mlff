"""Charge that neighbouring molecules induce, and the energy that this gains.

Two forms with the same outputs:

``response``  Every bond has a compliance s (charge moved per volt) that depends on its own molecule only. The
              induced increments follow from minimizing the energy in the field of the neighbours, so one
              number per bond sets both the induced dipole and its energy. Optionally every atom also has a
              polarizability, which gives it an induced dipole.
``network``   A network that sees the neighbours predicts the induced increments, and the compliance only sets
              what they cost (the form of docs/DESIGN.md).

Both are exactly zero for a molecule alone. Units: eV, angstrom, e.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn

from .charges import IncrementNetwork
from .networks import radial_basis
from .terms import charges_from_increments
from .units import COULOMB


def smeared_kernels(r2, sigma=1.0):
    """B0 = erf(a r)/r with a = 1/(sqrt(2) sigma), and B1, B2 with B_{n+1} = -(dB_n/dr)/r."""
    a = 1 / (math.sqrt(2) * sigma)
    r = r2.sqrt()
    gauss = 2 * a / math.sqrt(math.pi) * torch.exp(-(a**2) * r2)
    b0 = torch.erf(a * r) / r
    b1 = (b0 - gauss) / r2
    return b0, b1, (3 * b1 - 2 * a**2 * gauss) / r2


class Interaction:
    """Electrostatic potential and field of charges and dipoles, between the atom pairs given."""

    def __init__(self, positions, pairs, sigma=1.0):
        self.i, self.j = pairs
        self.n = len(positions)
        self.u = positions[self.i] - positions[self.j]
        self.b0, self.b1, self.b2 = smeared_kernels(self.u.square().sum(1), sigma)

    def _collect(self, at_i, at_j):
        out = at_i.new_zeros((self.n, *at_i.shape[1:]))
        return COULOMB * out.index_add(0, self.i, at_i).index_add(0, self.j, at_j)

    def potential(self, charges, dipoles=None):
        """Potential (V) at every atom."""
        at_i, at_j = charges[self.j] * self.b0, charges[self.i] * self.b0
        if dipoles is not None:
            at_i = at_i + self.b1 * (dipoles[self.j] * self.u).sum(1)
            at_j = at_j - self.b1 * (dipoles[self.i] * self.u).sum(1)
        return self._collect(at_i, at_j)

    def _dipole_field(self, p):
        """Field of the dipoles at the other end of every pair."""
        return self.b2[:, None] * self.u * (p * self.u).sum(1, keepdim=True) - self.b1[:, None] * p

    def field(self, charges, dipoles=None):
        """Field (V/A), minus the gradient of the potential, at every atom."""
        b1, u = self.b1[:, None], self.u
        at_i, at_j = charges[self.j, None] * b1 * u, -charges[self.i, None] * b1 * u
        if dipoles is not None:
            at_i, at_j = at_i + self._dipole_field(dipoles[self.j]), at_j + self._dipole_field(dipoles[self.i])
        return self._collect(at_i, at_j)


@dataclass
class Induced:
    """Result of one evaluation. ``energy_terms`` add up, over bonds and atoms, to the induction energy."""

    charges: torch.Tensor  # gas phase
    increments: torch.Tensor  # gas phase
    induced_charges: torch.Tensor
    dipoles: torch.Tensor | None
    bond_energy: torch.Tensor
    atom_energy: torch.Tensor
    compliance: torch.Tensor
    polarizability: torch.Tensor | None


class InductionNetwork(IncrementNetwork):
    """Gas-phase increments, and the induced ones in one of the forms described at the top of the file."""

    def __init__(self, form="response", atomic_dipoles=False, channels=64, layers=3, n_basis=12, cutoff=5.0):
        super().__init__(channels, layers, n_basis, cutoff)
        if form not in ("response", "network") or (form == "network" and atomic_dipoles):
            raise ValueError("form is response (with or without atomic dipoles) or network")
        self.form, self.atomic_dipoles = form, atomic_dipoles

        def head(n_in):
            return nn.Sequential(nn.Linear(n_in, channels), nn.SiLU(), nn.Linear(channels, 1))

        self.compliance = head(2 * channels + n_basis)
        if atomic_dipoles:
            self.polarizability = head(channels)
        if form == "network":
            self.neighbour_radial = nn.Sequential(
                nn.Linear(n_basis, channels), nn.SiLU(), nn.Linear(channels, channels, bias=False)
            )
            self.neighbour_sender = nn.Linear(channels, channels)
            self.neighbour_update = nn.Sequential(
                nn.Linear(2 * channels, channels), nn.SiLU(), nn.Linear(channels, channels)
            )
            self.induced = nn.Sequential(
                nn.Linear(4 * channels, channels), nn.SiLU(), nn.Linear(channels, 1, bias=False)
            )

    def _neighbour_increments(self, h, positions, bonds, between):
        """Antisymmetric function of the features with neighbours, minus the same without neighbours."""
        i, j = between
        r = (positions[i] - positions[j]).norm(dim=1)
        near = r < self.cutoff
        i, j = i[near], j[near]
        basis, switch = radial_basis(r[near], self.cutoff, self.n_basis)
        to, source = torch.cat([i, j]), torch.cat([j, i])
        message = self.neighbour_sender(h)[source] * (switch * self.neighbour_radial(basis)).repeat(2, 1)
        zero = torch.zeros_like(h)
        a, b = bonds.unbind(1)

        def antisymmetric(collected):
            e = self.neighbour_update(torch.cat([h, collected], 1))
            forward = self.induced(torch.cat([h[a], e[a], h[b], e[b]], 1))
            return (forward - self.induced(torch.cat([h[b], e[b], h[a], e[a]], 1))).squeeze(1)

        return antisymmetric(zero.index_add(0, to, message)) - antisymmetric(zero)

    def gas_phase(self, positions, numbers, inside, bonds):
        """Atom features, gas-phase increments, bond compliances and atomic polarizabilities (or None)."""
        h = self.features(positions, numbers, inside)
        i, j = bonds.unbind(1)
        basis, _ = radial_basis((positions[i] - positions[j]).norm(dim=1), self.cutoff, self.n_basis)
        forward, back = torch.cat([h[i], h[j], basis], 1), torch.cat([h[j], h[i], basis], 1)
        b = (self.bond(forward) - self.bond(back)).squeeze(1)
        s = 0.03 * nn.functional.softplus(self.compliance(forward) + self.compliance(back)).squeeze(1)
        alpha = None
        if self.atomic_dipoles:
            alpha = 0.05 * nn.functional.softplus(self.polarizability(h)).squeeze(1)
        return h, b, s, alpha

    def forward(self, positions, numbers, inside, bonds, between, external=None, iterations=8):
        """``between``: atom pairs of different molecules. ``external``: potential and field at the atoms."""
        gas = self.gas_phase(positions, numbers, inside, bonds)
        return self.respond(gas, positions, bonds, Interaction(positions, between), external, iterations, between)

    def respond(self, gas, positions, bonds, interaction, external=None, iterations=8, between=None):
        """Induced charges and dipoles for the output of ``gas_phase``.

        ``interaction`` gives potential and field of all molecules but the atom's own, in a cluster or in a
        periodic system.
        """
        h, b, s, alpha = gas
        n = len(positions)
        i, j = bonds.unbind(1)
        q = charges_from_increments(b, bonds, n)
        potential = interaction.potential(q)
        field = interaction.field(q) if self.atomic_dipoles else None
        if external is not None:
            potential = potential + external[0]
            field = field + external[1] if self.atomic_dipoles else None
        if self.form == "network":
            db, p = self._neighbour_increments(h, positions, bonds, between), None
            dq = charges_from_increments(db, bonds, n)
            back_potential = interaction.potential(dq)
        else:
            # Fixed-point iterations; the response of a neighbour is much smaller than the field causing it.
            back_potential, back_field = 0.0, 0.0
            for _ in range(iterations):
                total = potential + back_potential
                db = s * (total[i] - total[j])
                p = alpha[:, None] * (field + back_field) if self.atomic_dipoles else None
                dq = charges_from_increments(db, bonds, n)
                back_potential = interaction.potential(dq, p)
                back_field = interaction.field(dq, p) if self.atomic_dipoles else None
        drive = potential + 0.5 * back_potential
        bond_energy = db * (drive[j] - drive[i]) + 0.5 * db.square() / s
        atom_energy = torch.zeros_like(q)
        if p is not None:
            atom_energy = -(p * (field + 0.5 * back_field)).sum(1) + 0.5 * p.square().sum(1) / alpha
        return Induced(q, b, dq, p, bond_energy, atom_energy, s, alpha)


def external_potential(positions, charges, sites, sigma=1.0):
    """Potential and field at the atoms of external point charges, smeared like all others."""
    u = positions[:, None] - sites[None]
    b0, b1, _ = smeared_kernels(u.square().sum(2), sigma)
    return COULOMB * (b0 * charges).sum(1), COULOMB * ((b1 * charges)[..., None] * u).sum(1)
