"""CCSD(T) dimers (DES370K) as training data for the short-range network."""

import numpy as np
import torch
from ase import Atoms

from .conformations import split_by_key
from .longrange import LongRange
from .shortrange import graph
from .terms import coulomb_pairs, dispersion_pairs
from .topology import find_bonds, molecule_index
from .units import KCAL


def load_dimers(path, held_out, count, largest=5.0, seed=0):
    """Random dimers of small molecules, none of which is held out, and validation dimers.

    Dimers with a molecule of the validation split (5 % of the molecules) go to the second list. Those above
    ``largest`` kcal/mol are dropped. Every pair of molecules gets at most its share, so that the pairs with
    thousands of geometries do not dominate.
    """
    raw = np.load(path)
    data = {k: raw[k] for k in raw.files}
    keys = data["keys"]
    # Dimers with a held-out molecule (part 2) are in neither list.
    part = split_by_key(keys.ravel(), test=0.0, validation=0.05, held_out=held_out).reshape(-1, 2).max(axis=1)
    good = data["ccsd_t"] < largest * KCAL
    pair = np.unique(np.sort(keys, axis=1), axis=0, return_inverse=True)[1].ravel()
    random = np.random.default_rng(seed)
    lists = []
    for which, n in ((0, count), (1, max(300, count // 20))):
        index = random.permutation(np.nonzero(good & (part == which))[0])
        order = np.argsort(pair[index], kind="stable")
        rank = np.empty(len(index), dtype=int)
        first = np.r_[0, np.nonzero(np.diff(pair[index][order]))[0] + 1]
        rank[order] = np.arange(len(index)) - np.repeat(first, np.diff(np.r_[first, len(index)]))
        lists.append(index[np.argsort(rank, kind="stable")[:n]])
    return data, lists


def dimer(data, d):
    """Elements, positions and size of the first molecule of dimer ``d``."""
    atoms = slice(data["start"][d], data["start"][d + 1])
    return data["numbers"][atoms].astype(int), data["positions"][atoms].astype(float), int(data["n_first"][d])


def explicit_energies(terms: LongRange, dimers, device, size=128):
    """Coulomb, induction and dispersion energy (eV) of many dimers, shape (n, 3)."""
    out = []
    for start in range(0, len(dimers), size):
        part = dimers[start : start + size]
        offset = np.cumsum([0] + [len(z) for z, _, _ in part])
        numbers = np.concatenate([z for z, _, _ in part])
        x = np.concatenate([p for _, p, _ in part])
        lists = {"inside": [], "between": [], "bonds": []}
        for k, (z, p, n) in enumerate(part):
            i, j = np.triu_indices(len(z), 1)
            same = (i < n) == (j < n)
            lists["inside"].append(np.stack([i[same], j[same]]) + offset[k])
            lists["between"].append(np.stack([i[~same], j[~same]]) + offset[k])
            bonds = find_bonds(z, p)
            if (molecule_index(len(z), bonds) != (np.arange(len(z)) >= n)).any():
                # A contact shorter than a bond: take the bonds of the two molecules separately.
                bonds = np.concatenate([find_bonds(z[:n], p[:n]), find_bonds(z[n:], p[n:]) + n])
            lists["bonds"].append(bonds.T + offset[k])
        inside, between, bonds = (
            torch.as_tensor(np.concatenate(v, axis=1), device=device).long() for v in lists.values()
        )
        owner = torch.as_tensor(np.repeat(np.arange(len(part)), np.diff(offset)), device=device)
        x = torch.as_tensor(x, device=device).double()
        z = torch.as_tensor(numbers, device=device).long()
        with torch.no_grad():
            o = terms.induction(x, z, tuple(inside), bonds.T, tuple(between), iterations=terms.iterations)
            v, _ = terms.volumes(x, z, tuple(inside))
            pair_owner = owner[between[0]]
            zero = x.new_zeros(len(part))
            e_coul = zero.index_add(0, pair_owner, coulomb_pairs(x, o.charges, tuple(between)))
            e_ind = zero.index_add(0, owner[bonds[0]], o.bond_energy).index_add(0, owner, o.atom_energy)
            pairs = dispersion_pairs(
                x, z, v, tuple(between), damping=terms.volumes.damping, c8=terms.volumes.c8
            )
            e_disp = zero.index_add(0, pair_owner, pairs)
        out.append(torch.stack([e_coul, e_ind, e_disp], 1).cpu().numpy())
    return np.concatenate(out)


def triplet(item, network):
    """The dimer and its two molecules as separate systems; the energies combine as (1, -1, -1)."""
    z, x, n = item
    return [graph(Atoms(z[part], x[part]), network) for part in (slice(None), slice(n), slice(n, None))]


def interaction_energy(network, batch, training=False):
    """E(AB) - E(A) - E(B) for a batch made of triplets."""
    e = network(batch.to_dict(), training=training, compute_force=False)["energy"].double().reshape(-1, 3)
    return e[:, 0] - e[:, 1] - e[:, 2]
