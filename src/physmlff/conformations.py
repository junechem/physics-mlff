"""Conformations of many different molecules as flat tensors, cut into batches on demand."""

import hashlib

import numpy as np
import torch


def molecule_key(numbers, bonds, rounds=6):
    """A name for a molecule that depends only on its elements and bonds, not on the order of its atoms.

    Atoms are labelled repeatedly by their own label and those of their neighbours (Weisfeiler-Lehman).
    """
    neighbours = [[] for _ in numbers]
    for i, j in bonds:
        neighbours[i].append(j)
        neighbours[j].append(i)
    label = [str(int(z)) for z in numbers]
    for _ in range(rounds):
        around = [",".join(sorted(label[j] for j in near)) for near in neighbours]
        text = [f"{own}({others})" for own, others in zip(label, around, strict=True)]
        label = [hashlib.md5(t.encode()).hexdigest()[:12] for t in text]
    return hashlib.md5(",".join(sorted(label)).encode()).hexdigest()[:16]


def split_by_key(keys, validation=0.05, test=0.10, held_out=()):
    """0 (train), 1 (validation) or 2 (test) from the key alone, so it is the same in every data set."""
    draw = np.array([int(k[:8], 16) / 16**8 for k in keys])
    split = np.where(draw < test, 2, np.where(draw < test + validation, 1, 0))
    return np.where(np.isin(keys, list(held_out)), 2, split)


def ragged(start, size):
    """Flat indices of the blocks start[k] ... start[k] + size[k] - 1, and the block k of each of them."""
    owner = torch.repeat_interleave(torch.arange(len(size), device=size.device), size)
    before = torch.cumsum(size, 0) - size
    return start[owner] + torch.arange(len(owner), device=size.device) - before[owner], owner


def pairs_in_blocks(size):
    """All pairs (i < j) of atoms in the same block, for blocks of ``size`` atoms that follow each other."""
    n = int(size.max())
    i, j = torch.triu_indices(n, n, 1, device=size.device)
    before = torch.cumsum(size, 0) - size
    block, pair = (j < size[:, None]).nonzero(as_tuple=True)
    return before[block] + i[pair], before[block] + j[pair]


class Conformations:
    """Entries (one per molecule or dimer) with elements and bonds, each with any number of conformations.

    ``atom_start`` and ``bond_start`` are offsets of the entries into ``numbers`` and ``bonds``; bonds count
    atoms from the start of their entry, and ``molecule`` numbers the molecules in it. ``entry`` and ``position_start`` belong to the conformations.
    """

    def __init__(
        self,
        numbers,
        atom_start,
        bonds,
        bond_start,
        entry,
        position_start,
        positions,
        molecule=None,
        device="cpu",
    ):
        def index(a):
            return torch.as_tensor(np.asarray(a), device=device).long()

        self.numbers, self.bonds = index(numbers), index(bonds)
        self.atom_start, self.bond_start = index(atom_start), index(bond_start)
        self.entry, self.position_start = index(entry), index(position_start)
        self.positions = torch.as_tensor(np.asarray(positions), device=device)
        self.molecule = index(np.zeros(len(numbers)) if molecule is None else molecule)

    def __len__(self):
        return len(self.entry)

    def batch(self, index):
        """Positions, numbers, pairs inside each conformation, bonds, and the conformation of each atom."""
        entry = self.entry[index]
        size = self.atom_start[entry + 1] - self.atom_start[entry]
        atoms, owner = ragged(self.position_start[index], size)
        kinds, _ = ragged(self.atom_start[entry], size)
        n_bonds = self.bond_start[entry + 1] - self.bond_start[entry]
        bonds, bond_owner = ragged(self.bond_start[entry], n_bonds)
        first = torch.cumsum(size, 0) - size
        bonds = self.bonds[bonds] + first[bond_owner][:, None]
        return self.positions[atoms], self.numbers[kinds], pairs_in_blocks(size), bonds, owner

    def split_pairs(self, index, pairs):
        """The pairs from ``batch`` in two groups: inside one molecule, and between two molecules."""
        entry = self.entry[index]
        kinds, _ = ragged(self.atom_start[entry], self.atom_start[entry + 1] - self.atom_start[entry])
        molecule = self.molecule[kinds]
        same = molecule[pairs[0]] == molecule[pairs[1]]
        return (pairs[0][same], pairs[1][same]), (pairs[0][~same], pairs[1][~same])
