"""The induced charges and dipoles are the minimum of the energy they are said to minimize."""

import pytest
import torch
from ase.build import molecule

from physmlff.induction import InductionNetwork, Interaction, external_potential
from physmlff.terms import coulomb, intermolecular_pairs
from physmlff.topology import find_bonds, molecule_index

torch.manual_seed(0)
FORMS = [("response", False), ("response", True), ("network", False)]


def dimer(distance=3.2):
    a, b = molecule("CH3OH"), molecule("H2O")
    b.translate([0, distance, 0.4])
    both = a + b
    bonds = find_bonds(both.numbers, both.positions)
    owner = torch.as_tensor(molecule_index(len(both), bonds))
    i, j = torch.triu_indices(len(both), len(both), 1)
    same = owner[i] == owner[j]
    x = torch.tensor(both.positions)
    return x, torch.tensor(both.numbers), (i[same], j[same]), torch.tensor(bonds), intermolecular_pairs(owner)


def model(form, dipoles):
    return InductionNetwork(form, dipoles, channels=16, layers=2).double()


def test_potential_and_field_of_charges_match_the_coulomb_energy():
    x, _, _, _, pairs = dimer()
    q = torch.randn(len(x), dtype=torch.float64)
    x.requires_grad_()
    energy = coulomb(x, q, pairs)
    parts = Interaction(x, pairs)
    assert torch.isclose(energy, 0.5 * (q * parts.potential(q)).sum())
    force = -torch.autograd.grad(energy, x)[0]
    assert torch.allclose(force, q[:, None] * parts.field(q))


def test_dipole_terms_match_pairs_of_charges():
    """A dipole is two opposite charges close together."""
    x, _, _, _, pairs = dimer()
    p, q = torch.randn(len(x), 3, dtype=torch.float64), torch.randn(len(x), dtype=torch.float64)
    parts, step = Interaction(x, pairs), 1e-4
    direct = parts.potential(torch.zeros_like(q), p)
    shifted = torch.zeros_like(q)
    for k in range(3):
        for sign in (1, -1):
            moved = [x + sign * step * torch.eye(3, dtype=x.dtype)[k], x]
            for a in range(len(x)):  # charges p/(2 step) at the displaced position of one source atom
                y = moved[1].clone()
                y[a] = moved[0][a]
                source = torch.zeros_like(q)
                source[a] = sign * p[a, k] / (2 * step)
                shifted += Interaction(y, pairs).potential(source)
    assert torch.allclose(direct, shifted, atol=1e-5)
    # Reciprocity: the energy of p in the field of q equals that of q in the potential of p.
    assert torch.isclose((q * direct).sum(), -(p * parts.field(q)).sum())
    a, b = torch.randn_like(p), torch.randn_like(p)
    none = torch.zeros_like(q)
    assert torch.isclose((a * parts.field(none, b)).sum(), (b * parts.field(none, a)).sum())


@pytest.mark.parametrize("dipoles", [False, True])
def test_response_minimizes_the_energy(dipoles):
    x, z, inside, bonds, between = dimer()
    net = model("response", dipoles)
    out = net(x, z, inside, bonds, between, iterations=40)
    energy = (out.bond_energy.sum() + out.atom_energy.sum()).item()
    # At the minimum the energy is half the interaction with the field of the unperturbed neighbours.
    parts = Interaction(x, between)
    half = 0.5 * (out.induced_charges * parts.potential(out.charges)).sum()
    if dipoles:
        half = half - 0.5 * (out.dipoles * parts.field(out.charges)).sum()
    assert energy == pytest.approx(half.item(), rel=1e-6)
    assert energy < 0


@pytest.mark.parametrize("form, dipoles", FORMS)
def test_nothing_is_induced_without_neighbours(form, dipoles):
    x, z, inside, bonds, _ = dimer()
    none = (torch.empty(0, dtype=torch.long),) * 2
    out = model(form, dipoles)(x, z, inside, bonds, none)
    assert out.induced_charges.abs().max() == 0
    assert out.bond_energy.abs().max() == 0


@pytest.mark.parametrize("form, dipoles", FORMS)
def test_induced_charge_does_not_depend_on_bond_direction(form, dipoles):
    x, z, inside, bonds, between = dimer()
    net = model(form, dipoles)
    a, b = net(x, z, inside, bonds, between), net(x, z, inside, bonds.flip(1), between)
    assert torch.allclose(a.induced_charges, b.induced_charges)
    assert torch.allclose(a.bond_energy, b.bond_energy)
    first = torch.zeros(len(x), dtype=x.dtype).index_add(
        0, torch.as_tensor(molecule_index(len(x), bonds)), a.induced_charges
    )
    assert first.abs().max() < 1e-12  # both molecules stay neutral


def test_external_charges_act_like_a_neighbour_that_does_not_respond():
    x, z, inside, bonds, between = dimer()
    net = model("response", True)
    q = torch.randn(4, dtype=torch.float64)
    sites = torch.randn(4, 3, dtype=torch.float64) + 6.0
    potential, field = external_potential(x, q, sites)
    y = torch.cat([x, sites]).requires_grad_()
    i, j = torch.meshgrid(torch.arange(len(x)), torch.arange(len(x), len(y)), indexing="ij")
    parts = Interaction(y, (i.flatten(), j.flatten()))
    charges = torch.cat([torch.zeros(len(x), dtype=x.dtype), q])
    assert torch.allclose(potential, parts.potential(charges)[: len(x)])
    assert torch.allclose(field, parts.field(charges)[: len(x)])
    alone = net(x, z, inside, bonds, between)
    pushed = net(x, z, inside, bonds, between, external=(potential, field))
    assert not torch.allclose(alone.induced_charges, pushed.induced_charges)
