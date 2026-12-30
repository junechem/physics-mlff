"""Batches of a fixed size contain exactly the systems asked for, and the padding touches none of them."""

import numpy as np
import pytest
import torch
from ase.build import molecule

from physmlff.induction import InductionNetwork
from physmlff.longrange import LongRange
from physmlff.systems import fill, from_list, make_batch
from physmlff.topology import find_bonds
from physmlff.volumes import VolumeNetwork

CUTOFF = 4.5


def system(names, distance=3.5):
    parts = [molecule(n) for n in names]
    x = np.concatenate([p.positions + [0, k * distance, 0.2] for k, p in enumerate(parts)])
    z = np.concatenate([p.numbers for p in parts])
    m = np.repeat(np.arange(len(parts)), [len(p) for p in parts])
    return z, x, m, float(len(z)), np.full_like(x, len(z)), 1.0, np.ones(len(z))


def test_batch_holds_the_systems_and_their_pairs():
    items = [system(["CH3OH", "H2O"]), system(["C6H6"]), system(["CH4", "CH4", "H2O"])]
    data = from_list(items, CUTOFF, "cpu")
    lookup = torch.arange(119)
    chosen = [2, 0]
    batch = make_batch([(data, chosen)], lookup, CUTOFF, 64, 900)
    assert batch.positions.shape == (64, 3) and batch.edges.shape == (2, 900)
    assert batch.numbers.tolist() == np.concatenate([items[k][0] for k in chosen]).tolist()
    assert batch.energy.tolist() == [items[k][3] for k in chosen]
    distance = (batch.positions[batch.edges[0]] - batch.positions[batch.edges[1]]).norm(dim=1)
    real = (batch.edges < batch.n).all(0)
    assert real.sum() == data.edges[chosen].sum()
    assert (distance[real] < CUTOFF).all()
    # Padding pairs connect padding atoms only, never at zero distance, and lie beyond the cutoff.
    assert (batch.edges[:, ~real] >= batch.n).all() and (distance[~real] > CUTOFF).all()
    assert (batch.owner[batch.edges[0, real]] == batch.owner[batch.edges[1, real]]).all()


def test_molecules_are_counted_per_system():
    data = from_list([system(["C6H6"]), system(["CH4", "H2O"])], CUTOFF, "cpu")
    batch = make_batch([(data, [0, 1])], torch.arange(119), CUTOFF, 40, 900)
    assert batch.several.tolist() == [False, True, True]
    assert torch.bincount(batch.molecule).tolist() == [12, 5, 3]


def test_a_batch_that_is_too_small_is_refused():
    data = from_list([system(["C6H6"])], CUTOFF, "cpu")
    with pytest.raises(ValueError, match="fit"):
        make_batch([(data, [0])], torch.arange(119), CUTOFF, 13, 900)


def test_fill_respects_both_limits():
    atoms, edges = np.array([5, 5, 5, 5]), np.array([10, 10, 90, 10])
    order = np.arange(4)
    assert fill(order, atoms, edges, 12, 1000, 0) == 2
    assert fill(order, atoms, edges, 100, 50, 0) == 2
    assert fill(order, atoms, edges, 100, 1000, 1) == 4


def test_batched_explicit_forces_equal_single_ones():
    torch.manual_seed(0)
    terms = LongRange(InductionNetwork("response", True, 16, 2), VolumeNetwork(16, 2), 5).double()
    items = [system(["CH3OH", "H2O"]), system(["CH4", "CH3CHO", "H2O"], 3.8)]
    start = np.cumsum([0] + [len(i[0]) for i in items])
    x = torch.tensor(np.concatenate([i[1] for i in items])).requires_grad_()
    z = torch.tensor(np.concatenate([i[0] for i in items]))
    owner = torch.tensor(np.repeat([0, 1], np.diff(start)))
    molecule_of = torch.tensor(np.concatenate([i[2] for i in items]))
    bonds = torch.tensor(np.concatenate([find_bonds(i[0], i[1]) + s for i, s in zip(items, start, strict=False)]))
    i, j = torch.triu_indices(len(z), len(z), 1)
    together = owner[i] == owner[j]
    same = together & (molecule_of[i] == molecule_of[j])
    other = together & ~same
    energy = terms.batched(x, z, (i[same], j[same]), (i[other], j[other]), bonds, owner, 2)
    force = -torch.autograd.grad(energy.sum(), x)[0]
    for k, item in enumerate(items):
        own = torch.tensor(find_bonds(item[0], item[1]))
        e, f, _ = terms.energy_and_forces(torch.tensor(item[1]), torch.tensor(item[0]), torch.tensor(item[2]), own)
        assert energy[k].sum().item() == pytest.approx(e.item(), abs=1e-10)
        assert torch.allclose(force[start[k] : start[k + 1]], f, atol=1e-10)


def test_only_the_clusters_use_the_second_head():
    main, clusters = (from_list([system(["CH4", "H2O"])], CUTOFF, "cpu") for _ in range(2))
    assert make_batch([(main, [0])], torch.arange(119), CUTOFF, 40, 900).cluster_head is None
    clusters.cluster_head = True
    batch = make_batch([(main, [0]), (clusters, [0]), (main, [0])], torch.arange(119), CUTOFF, 40, 900)
    assert batch.cluster_head.tolist() == [False] * 8 + [True] * 8 + [False] * 24
