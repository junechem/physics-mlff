import numpy as np
import pytest
import torch
from ase.build import molecule as build

from physmlff.splinter import OWN_MOLECULES, molecule_names, split_dimers, split_molecules
from physmlff.volumes import VolumeNetwork


@pytest.fixture
def network():
    torch.manual_seed(0)
    net = VolumeNetwork(channels=16, layers=2).double()
    torch.nn.init.normal_(net.readout[-1].weight)
    return net


def ethanol():
    atoms = build("CH3CH2OH")
    i, j = torch.triu_indices(len(atoms), len(atoms), 1)
    return torch.tensor(atoms.positions), torch.tensor(atoms.numbers), (i, j)


def test_volumes_do_not_change_on_rotation(network):
    x, z, inside = ethanol()
    rotation = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))[0]
    assert torch.allclose(network(x, z, inside)[0], network(x @ rotation + 3.0, z, inside)[0], atol=1e-10)


def test_volumes_follow_the_order_of_the_atoms(network):
    x, z, inside = ethanol()
    order = torch.randperm(len(z))
    assert torch.allclose(network(x[order], z[order], inside)[0], network(x, z, inside)[0][order], atol=1e-10)


def test_volumes_are_smooth_at_the_cutoff(network):
    z, inside = torch.tensor([6, 8]), (torch.tensor([0]), torch.tensor([1]))

    def volume(r):
        return network(torch.tensor([[0.0, 0, 0], [r, 0, 0]], dtype=torch.float64), z, inside)[0]

    assert torch.allclose(volume(network.cutoff - 1e-4), volume(network.cutoff + 1e-4), atol=1e-6)


def test_no_layers_means_one_value_per_element():
    x, z, inside = ethanol()
    v, correction = VolumeNetwork(layers=0)(x, z, inside)
    assert len(v.unique()) == 1 and not correction.any()


def test_held_out_molecules_never_occur_in_training():
    names = np.array([f"M{k}-{c}" for k in range(60) for c in (1, 2)] + sorted(OWN_MOLECULES))
    split = split_molecules(names)
    for base in np.unique(molecule_names(names)):
        assert len(set(split[molecule_names(names) == base])) == 1, (
            "conformers of one molecule were separated"
        )
    assert (split[-len(OWN_MOLECULES) :] == 2).all()
    pairs = np.random.default_rng(0).integers(len(names), size=(500, 2))
    training = pairs[split_dimers(pairs, split) == 0]
    assert len(training) and (split[training] == 0).all()
