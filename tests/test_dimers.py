"""Batched dimer energies equal single ones, and held-out molecules stay out of the training dimers."""

import numpy as np
import pytest
import torch
from ase.build import molecule

from physmlff.conformations import molecule_key
from physmlff.dimers import explicit_energies, load_dimers
from physmlff.induction import InductionNetwork
from physmlff.longrange import LongRange
from physmlff.topology import find_bonds
from physmlff.volumes import VolumeNetwork


def pair(first, second, distance):
    a, b = molecule(first), molecule(second)
    b.translate([0, distance, 0.3])
    return np.r_[a.numbers, b.numbers], np.r_[a.positions, b.positions], len(a)


def test_batched_energies_equal_single_ones():
    torch.manual_seed(0)
    terms = LongRange(InductionNetwork("response", True, 16, 2), VolumeNetwork(16, 2), 5).double()
    items = [pair("CH3OH", "H2O", 3.6), pair("CH4", "CH3CHO", 4.0), pair("H2O", "H2O", 2.9)]
    together = explicit_energies(terms, items, "cpu")
    for row, (z, x, n) in zip(together, items, strict=True):
        owner = torch.as_tensor((np.arange(len(z)) >= n).astype(int))
        single = terms(torch.tensor(x), torch.tensor(z), owner, torch.tensor(find_bonds(z, x)))
        assert row == pytest.approx([single[k].item() for k in ("coulomb", "induction", "dispersion")])


def test_held_out_molecules_are_in_no_list(tmp_path):
    names = ["CH3OH", "H2O", "CH4", "CH3CHO", "NH3", "C2H6", "C2H4"]
    keys = {n: molecule_key(m.numbers, find_bonds(m.numbers, m.positions)) for n in names if (m := molecule(n))}
    items = [(a, b) for a in names for b in names] * 5
    built = [pair(a, b, 4.0) for a, b in items]
    np.savez(
        tmp_path / "dimers.npz",
        keys=np.array([[keys[a], keys[b]] for a, b in items]),
        ccsd_t=np.zeros(len(items)),
        start=np.cumsum([0] + [len(z) for z, _, _ in built]),
        n_first=[n for _, _, n in built],
        numbers=np.concatenate([z for z, _, _ in built]),
        positions=np.concatenate([x for _, x, _ in built]),
    )
    data, (train, valid) = load_dimers(tmp_path / "dimers.npz", [keys["CH3OH"]], 1000)
    assert len(train) and not (data["keys"][np.r_[train, valid]] == keys["CH3OH"]).any()
    assert not set(map(tuple, data["keys"][train])) & set(map(tuple, data["keys"][valid]))
    assert len(np.unique(train)) == len(train)
