"""Forces, symmetry and limits of the combined long-range terms, with random network weights."""

import pytest
import torch
from ase.build import molecule

from physmlff.induction import InductionNetwork
from physmlff.longrange import LongRange
from physmlff.topology import find_bonds, molecule_index
from physmlff.volumes import VolumeNetwork


@pytest.fixture
def model():
    torch.manual_seed(1)
    return LongRange(InductionNetwork("response", True, 16, 2), VolumeNetwork(16, 2), 6).double()


@pytest.fixture
def cluster():
    atoms = molecule("CH3OH")
    for shift in ([0, 4.2, 0.3], [4.8, 0.5, 0.0]):
        other = molecule("CH3CHO")
        other.translate(shift)
        atoms += other
    bonds = find_bonds(atoms.numbers, atoms.positions)
    owner = torch.as_tensor(molecule_index(len(atoms), bonds))
    assert owner.max() == 2
    return torch.tensor(atoms.positions), torch.tensor(atoms.numbers), owner, torch.tensor(bonds)


FIELD = (
    torch.tensor([[8.0, 0, 0], [0, -6.0, 1]], dtype=torch.float64),
    torch.tensor([0.4, -0.4], dtype=torch.float64),
)


@pytest.mark.parametrize("field", [(None, None), FIELD])
def test_forces_are_the_derivative_of_the_energy(model, cluster, field):
    x, *rest = cluster
    _, forces, _ = model.energy_and_forces(x, *rest, *field)
    step = 1e-4
    for atom, axis in ((0, 0), (5, 1), (9, 2)):
        moved = [x.clone(), x.clone()]
        moved[0][atom, axis] += step
        moved[1][atom, axis] -= step
        up, down = (sum(model(y, *rest, *field).values()) for y in moved)
        assert forces[atom, axis].item() == pytest.approx(-(up - down).item() / (2 * step), abs=1e-6)


def test_energy_is_unchanged_by_rotation_and_no_net_force(model, cluster):
    x, *rest = cluster
    turn = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))[0]
    energy, forces, _ = model.energy_and_forces(x, *rest)
    turned, turned_forces, _ = model.energy_and_forces(x @ turn, *rest)
    assert turned.item() == pytest.approx(energy.item(), rel=1e-9)
    assert torch.allclose(turned_forces, forces @ turn, atol=1e-9)
    assert forces.sum(0).abs().max() < 1e-10


def test_single_molecule_has_no_long_range_energy(model, cluster):
    x, z, owner, bonds = cluster
    one = owner == 0
    energy, forces, _ = model.energy_and_forces(x[one], z[one], owner[one], bonds[owner[bonds[:, 0]] == 0])
    assert energy == 0 and forces.abs().max() == 0
