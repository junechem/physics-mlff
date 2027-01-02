"""The seven systems of a trimer combine to the three-molecule energy and its forces."""

import numpy as np
import torch
from ase import Atoms
from ase.build import molecule

from physmlff.systems import make_batch
from physmlff.trimers import Trimers


def toy_energy(x, m):
    """Atom pairs, and atom triples of three different molecules; only the triples are a three-molecule energy."""
    d = (x[:, None] - x[None] + 1e-9).norm(dim=-1)
    pairs = torch.exp(-d).sum()
    i, j, k = (v.reshape(-1) for v in torch.meshgrid(*[torch.arange(len(x))] * 3, indexing="ij"))
    use = (m[i] < m[j]) & (m[j] < m[k])
    i, j, k = i[use], j[use], k[use]
    triples = torch.exp(-(d[i, j] + d[j, k] + d[i, k]) / 10).sum()
    return pairs + triples, triples


def trimer(names, shift):
    parts = [molecule(n) for n in names]
    atoms = Atoms()
    for k, p in enumerate(parts):
        p.positions += [0.5 * k * shift, 3.5 * k, 0.9 * (k == 1)]
        atoms += p
    atoms.arrays["molecule"] = np.repeat(np.arange(3), [len(p) for p in parts])
    x = torch.tensor(atoms.positions, requires_grad=True)
    _, triples = toy_energy(x, torch.as_tensor(atoms.arrays["molecule"]))
    atoms.info["REF_three_energy"] = triples.item()
    atoms.arrays["REF_three_forces"] = -torch.autograd.grad(triples, x)[0].numpy()
    return atoms


def test_signs_and_order():
    rows = [
        trimer(["H2O", "CH4", "CH3OH"], 1.0),
        trimer(["CH4", "CH4", "H2O"], 0.3),
        trimer(["H2O"] * 3, 2.0),
    ]
    data = Trimers(rows, None, 4.5, "cpu")
    pick = np.array([2, 0])
    batch = make_batch([(data.systems, data.index(pick))], torch.arange(119), 4.5, 200, 4000)
    x = batch.positions[: batch.n].double().requires_grad_()
    molecule_of = batch.molecule[: batch.n]
    energy = torch.stack(
        [toy_energy(x[batch.owner == k], molecule_of[batch.owner == k])[0] for k in range(14)]
    )
    force = -torch.autograd.grad(energy.sum(), x)[0]
    miss, atom, whole = data.errors(pick, energy.detach(), force)
    assert miss.abs().max() < 1e-5
    assert atom.abs().max() < 1e-5 and len(atom) == len(rows[2]) + len(rows[0])
    assert whole.abs().max() < 1e-5 and len(whole) == 6
    # The targets are not zero, so the zeros above mean something.
    assert data.energy.min() > 1e-3 and max(f.abs().max() for f in data.forces) > 1e-3


def test_pairs():
    """With two molecules per group the same class gives E(AB) - E(A) - E(B) and its forces."""
    rows = []
    for names, shift in ((["H2O", "CH3OH"], 0.4), (["CH4", "H2O"], 1.0), (["H2O", "H2O"], 0.1)):
        atoms = trimer([*names, "H2O"], shift)
        atoms = atoms[atoms.arrays["molecule"] < 2]
        x, m = torch.tensor(atoms.positions, requires_grad=True), atoms.arrays["molecule"]
        between = torch.exp(-torch.cdist(x[m == 0], x[m == 1])).sum() * 2
        atoms.info["REF_pair_energy"] = between.item()
        atoms.arrays["REF_pair_forces"] = -torch.autograd.grad(between, x)[0].numpy()
        rows.append(atoms)
    data, pick = Trimers(rows, None, 4.5, "cpu", count=2), np.array([2, 0])
    batch = make_batch([(data.systems, data.index(pick))], torch.arange(119), 4.5, 200, 4000)
    x = batch.positions[: batch.n].double().requires_grad_()
    energy = torch.stack(
        [torch.exp(-torch.cdist(y, y, compute_mode="donot_use_mm_for_euclid_dist") - 1e-9).sum()
         for y in (x[batch.owner == k] for k in range(6))]
    )
    force = -torch.autograd.grad(energy.sum(), x)[0]
    miss, atom, whole = data.errors(pick, energy.detach(), force)
    assert miss.abs().max() < 1e-5 and atom.abs().max() < 1e-5
    assert whole.abs().max() < 1e-5 and len(whole) == 4 and len(atom) == len(rows[2]) + len(rows[0])
