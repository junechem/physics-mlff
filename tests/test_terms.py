import math

import numpy as np
import pytest
import torch
from ase.build import molecule as build

from physmlff import terms
from physmlff.topology import find_bonds, molecule_index
from physmlff.units import COULOMB, KCAL

torch.set_default_dtype(torch.float64)


@pytest.fixture
def benzene_dimer():
    one = build("C6H6")
    x = np.concatenate([one.positions, one.positions + [0.4, 1.1, 4.2]])
    numbers = np.concatenate([one.numbers] * 2)
    bonds = find_bonds(numbers, x)
    return torch.tensor(x), numbers, torch.tensor(bonds), torch.tensor(molecule_index(len(x), bonds))


def test_bond_search_finds_two_benzenes(benzene_dimer):
    _, _, bonds, molecule = benzene_dimer
    assert len(bonds) == 24
    assert molecule.bincount().tolist() == [12, 12]


def test_every_molecule_is_neutral(benzene_dimer):
    x, _, bonds, molecule = benzene_dimer
    q = terms.charges_from_increments(torch.randn(len(bonds)), bonds, len(x))
    assert torch.zeros(2).index_add(0, molecule, q).abs().max() < 1e-14


def test_dipole_is_sum_of_increments_times_bond_vectors(benzene_dimer):
    x, _, bonds, _ = benzene_dimer
    b = torch.randn(len(bonds))
    q = terms.charges_from_increments(b, bonds, len(x))
    assert torch.allclose(q @ x, b @ (x[bonds[:, 1]] - x[bonds[:, 0]]))


def test_pairs_are_only_between_molecules(benzene_dimer):
    *_, molecule = benzene_dimer
    i, j = terms.intermolecular_pairs(molecule)
    assert len(i) == 144 and (molecule[i] != molecule[j]).all()


def test_coulomb_becomes_point_charges_at_long_range():
    x, q = torch.tensor([[0.0, 0, 0], [8.0, 0, 0]]), torch.tensor([0.3, -0.5])
    pair = (torch.tensor([0]), torch.tensor([1]))
    assert terms.coulomb(x, q, pair).item() == pytest.approx(-0.15 * COULOMB / 8.0, rel=1e-12)


def test_dispersion_long_range_limit_and_volume_scaling():
    x, pair = torch.tensor([[0.0, 0, 0], [40.0, 0, 0]]), (torch.tensor([0]), torch.tensor([1]))
    c6 = terms.free_atom([6])[0].item()
    for v in (1.0, 0.8):
        e = terms.dispersion(x, [6, 6], torch.tensor([v, v]), pair, c8=0.0).item()
        assert e == pytest.approx(-c6 * v**2 / 40.0**6, rel=1e-5)


def test_c8_part_follows_the_d3_recipe():
    x, pair = torch.tensor([[0.0, 0, 0], [40.0, 0, 0]]), (torch.tensor([0]), torch.tensor([1]))
    v, numbers = torch.ones(2), [6, 8]
    with_c8, without = (terms.dispersion(x, numbers, v, pair, c8=k).item() for k in (1.0, 0.0))
    _, _, root_q = terms.free_atom(numbers)
    assert with_c8 / without - 1 == pytest.approx(3 * root_q.prod().item() / 40.0**2, rel=1e-4)


def test_elements_without_parameters_are_refused():
    with pytest.raises(ValueError):
        terms.free_atom([6, 7, 3])


def test_dispersion_reproduces_tkatchenko_scheffler_benzene():
    """Volume ratios typical of benzene give the C6 values used in the pilot study (kcal/mol A^6)."""
    c6 = terms.free_atom([6, 1])[0] * torch.tensor([0.806, 0.610]) ** 2 / KCAL
    assert c6.tolist() == pytest.approx([417.5, 33.3], rel=0.01)


def test_forces_match_finite_differences(benzene_dimer):
    """Charges and volumes that depend on geometry must contribute to the forces."""
    x, numbers, bonds, molecule = benzene_dimer
    pairs = terms.intermolecular_pairs(molecule)

    def energy(y):
        length = (y[bonds[:, 1]] - y[bonds[:, 0]]).norm(dim=1)
        b = 0.1 * torch.sin(3 * length)
        induced = 0.02 * torch.cos(2 * length)
        v = 0.8 + 0.05 * torch.tanh(y[:, 0])
        q = terms.charges_from_increments(b + induced, bonds, len(y))
        return terms.coulomb(y, q, pairs) + terms.polarization_cost(induced, 5.0) + terms.dispersion(y, numbers, v, pairs)

    assert torch.autograd.gradcheck(energy, x.clone().requires_grad_(True), eps=1e-5, atol=1e-7)


def test_polarization_cost():
    assert terms.polarization_cost(torch.tensor([0.1, -0.2]), 4.0).item() == pytest.approx(0.1)
    assert math.isfinite(terms.polarization_cost(torch.zeros(3), 1.0).item())
