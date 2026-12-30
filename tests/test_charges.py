import numpy as np
import pytest
import torch
from ase.build import molecule as build

from physmlff.charges import IncrementNetwork, multipoles, traceless
from physmlff.conformations import Conformations, molecule_key, split_by_key
from physmlff.topology import find_bonds


@pytest.fixture
def data():
    """Water, benzene and methanol, with two conformations of methanol."""
    atoms = [build(n) for n in ("H2O", "C6H6", "CH3OH")]
    bonds = [find_bonds(a.numbers, a.positions) for a in atoms]
    entry = [2, 0, 1, 2]
    size = [len(a) for a in atoms]
    x = [atoms[k].positions + 0.02 * n for n, k in enumerate(entry)]
    return Conformations(
        np.concatenate([a.numbers for a in atoms]),
        np.cumsum([0] + size),
        np.concatenate(bonds),
        np.cumsum([0] + [len(b) for b in bonds]),
        entry,
        np.cumsum([0] + [size[k] for k in entry]),
        np.concatenate(x),
    )


@pytest.fixture
def network():
    torch.manual_seed(1)
    return IncrementNetwork(channels=16, layers=2).double()


def test_batch_puts_every_piece_in_its_place(data):
    x, z, (i, j), bonds, owner = data.batch(torch.tensor([3, 1, 2]))
    assert z.tolist() == [6, 8, 1, 1, 1, 1] + [8, 1, 1] + [6] * 6 + [1] * 6
    assert (owner[i] == owner[j]).all() and len(i) == 15 + 3 + 66
    assert len(bonds) == 5 + 2 + 12 and (owner[bonds[:, 0]] == owner[bonds[:, 1]]).all()
    length = (x[bonds[:, 0]] - x[bonds[:, 1]]).norm(dim=1)
    assert length.min() > 0.9 and length.max() < 1.5


def test_equivalent_atoms_have_no_increment_between_them(data, network):
    x, z, inside, bonds, _ = data.batch(torch.tensor([2]))
    b = network.increments(x, z, inside, bonds)
    ring = (z[bonds] == 6).all(1)
    # The coordinates are only symmetric to about 1e-6 angstrom.
    assert ring.sum() == 6 and b[ring].abs().max() < 1e-6 and b[~ring].abs().min() > 1e-3


def test_direction_of_a_bond_does_not_change_the_charges(data, network):
    x, z, inside, bonds, _ = data.batch(torch.tensor([0, 1]))
    assert torch.allclose(network(x, z, inside, bonds)[0], network(x, z, inside, bonds.flip(1))[0])


def test_dipole_of_neutral_molecules_does_not_depend_on_the_origin(data, network):
    x, z, inside, bonds, owner = data.batch(torch.arange(4))
    q = network(x, z, inside, bonds)[0]
    here, there = (multipoles(x + s, q, owner, 4)[0] for s in (0.0, 7.0))
    assert torch.allclose(here, there, atol=1e-10)


def test_quadrupole_of_a_known_arrangement():
    x = torch.tensor([[0, 0, 1.0], [0, 0, 0], [0, 0, -1]], dtype=torch.float64)
    q = torch.tensor([1.0, -2, 1], dtype=torch.float64)
    dipole, quadrupole = multipoles(x, q, torch.zeros(3, dtype=torch.long), 1)
    assert not dipole.any()
    expected = torch.tensor([-2 / 3, -2 / 3, 4 / 3], dtype=torch.float64)
    assert torch.allclose(quadrupole[0].diagonal(), expected)
    assert torch.allclose(traceless(quadrupole), quadrupole)


def test_molecule_key_ignores_atom_order_but_not_connectivity():
    def key(name, order=None):
        a = build(name)
        a = a if order is None else a[order]
        return molecule_key(a.numbers, find_bonds(a.numbers, a.positions))

    order = np.random.default_rng(0).permutation(9)
    assert key("CH3CH2OH") == key("CH3CH2OH", order)
    assert key("CH3CH2OH") != key("CH3OCH3")
    assert split_by_key([key("C6H6")], held_out=[key("C6H6")]).tolist() == [2]
