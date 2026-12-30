#!/usr/bin/env python3
"""Collect the neutral H, C, N, O entries of SPICE 2 (molecules and dimers) into one HDF5 file.

An entry is kept if every molecule in it is neutral by its SMILES string. Bonds come from the median geometry
of all conformations, so a stretched bond in one of them does not matter; the bond graph must have as many
pieces as the SMILES string.

Units: angstrom, eV, elementary charges. Every conformation is moved to its geometric centre. The dipole of a
neutral system does not change with that, and the quadrupole is moved along with it; only its traceless part,
the sum of q (x x - r^2 / 3), is stored.
"""

import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from ase.data import covalent_radii

from physmlff.conformations import molecule_key
from physmlff.topology import molecule_index
from physmlff.units import BOHR, HARTREE

ELEMENTS = [1, 6, 7, 8]
FIELDS = ("conformations", "scf_dipole", "scf_quadrupole", "dft_total_energy", "dft_total_gradient")


def formal_charge(smiles):
    """Net charge of a SMILES string: the sum over its bracket atoms."""
    total = 0
    for sign, count in re.findall(r"\[[^\]]*?([+-]+)(\d*)(?::\d+)?\]", smiles):
        total += (1 if sign[0] == "+" else -1) * (int(count) if count else len(sign))
    return total


def median_bonds(numbers, positions, tolerance=1.25):
    """Bonded pairs (i < j), from the median distance over all conformations."""
    distance = np.median(np.linalg.norm(positions[:, :, None] - positions[:, None], axis=-1), axis=0)
    radii = covalent_radii[numbers]
    i, j = np.nonzero(np.triu(distance < tolerance * (radii[:, None] + radii[None]), k=1))
    return np.stack([i, j], axis=1)


def centred(positions, dipole, quadrupole):
    """Positions about their mean, and the traceless quadrupole of a neutral system about the same point."""
    centre = positions.mean(axis=1)
    cross = centre[:, :, None] * dipole[:, None, :]
    moved = quadrupole - cross - cross.transpose(0, 2, 1)
    trace = np.trace(moved, axis1=1, axis2=2) / 3
    return positions - centre[:, None], moved - trace[:, None, None] * np.eye(3)


def read_entries(path, names):
    """The wanted entries among ``names``, and a count of what happened to all of them."""
    count = {"entries": 0, "other elements": 0, "charged": 0, "bonds unclear": 0, "incomplete": 0, "kept": 0}
    entries = []
    with h5py.File(path, "r") as spice:
        for name in names:
            group = spice[name]
            count["entries"] += 1
            numbers = group["atomic_numbers"][()].astype(int)
            smiles = group["smiles"].asstr()[0]
            if not np.isin(numbers, ELEMENTS).all():
                count["other elements"] += 1
                continue
            pieces = smiles.split(".")
            if any(formal_charge(p) for p in pieces):
                count["charged"] += 1
                continue
            if any(field not in group for field in FIELDS):
                count["incomplete"] += 1
                continue
            x, dipole, quadrupole, energy, gradient = (group[f][()].astype(float) for f in FIELDS)
            x, dipole, quadrupole = x * BOHR, dipole * BOHR, quadrupole * BOHR**2
            bonds = median_bonds(numbers, x)
            molecule = molecule_index(len(numbers), bonds)
            if molecule.max() + 1 != len(pieces):
                count["bonds unclear"] += 1
                continue
            finite = [
                np.isfinite(a.reshape(len(x), -1)).all(1) for a in (x, dipole, quadrupole, energy, gradient)
            ]
            good = np.logical_and.reduce(finite)
            if not good.any():
                count["incomplete"] += 1
                continue
            x, quadrupole = centred(x, dipole, quadrupole)
            keys = []
            for m in range(len(pieces)):
                atoms = np.nonzero(molecule == m)[0]
                own = bonds[molecule[bonds[:, 0]] == m]
                keys.append(molecule_key(numbers[atoms], np.searchsorted(atoms, own)))
            count["kept"] += 1
            entries.append(
                {
                    "name": name,
                    "smiles": smiles,
                    "subset": group["subset"].asstr()[0],
                    "keys": ",".join(keys),
                    "numbers": numbers,
                    "bonds": bonds,
                    "molecule": molecule,
                    "positions": x[good].astype(np.float32),
                    "dipole": dipole[good],
                    "quadrupole": quadrupole[good],
                    "energy": energy[good] * HARTREE,
                    "forces": (-gradient[good] * HARTREE / BOHR).astype(np.float32),
                }
            )
    return count, entries


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path, help="SPICE-2.0.1.hdf5")
    parser.add_argument("out", type=Path, help="output HDF5 file")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    with h5py.File(args.source, "r") as spice:
        names = list(spice)
        example = spice[names[0]]
        print("units:", {f: example[f].attrs.get("units") for f in FIELDS})
    parts = np.array_split(names, max(args.workers * 8, 1))
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(read_entries, [args.source] * len(parts), parts))
    entries = [e for _, part in results for e in part]
    count = {k: sum(c[k] for c, _ in results) for k in results[0][0]}
    n_atoms = np.array([len(e["numbers"]) for e in entries])
    n_conf = np.array([len(e["energy"]) for e in entries])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.out, "w") as out:
        for field in ("name", "smiles", "subset", "keys"):
            out.create_dataset(field, data=[e[field] for e in entries], dtype=h5py.string_dtype())
        for field in ("numbers", "bonds", "molecule", "dipole", "quadrupole", "energy"):
            out[field] = np.concatenate([e[field] for e in entries])
        for field in ("positions", "forces"):
            out[field] = np.concatenate([e[field].reshape(-1, 3) for e in entries])
        out["atom_start"] = np.cumsum([0, *n_atoms])
        out["bond_start"] = np.cumsum([0] + [len(e["bonds"]) for e in entries])
        out["entry"] = np.repeat(np.arange(len(entries)), n_conf)
        out["position_start"] = np.cumsum([0, *np.repeat(n_atoms, n_conf)])
    print(count)
    subsets, inverse = np.unique([e["subset"] for e in entries], return_inverse=True)
    for k, subset in enumerate(subsets):
        print(
            f"  {subset:55s} {(inverse == k).sum():7d} entries {n_conf[inverse == k].sum():9d} conformations"
        )


if __name__ == "__main__":
    main()
