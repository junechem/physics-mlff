#!/usr/bin/env python3
"""Subtract basis set superposition error from the energies and forces of the vacuum clusters.

Reads <clusters>/<molecule>.xyz and <corrections>/<molecule>_<frame>_<molecule number>.npz, one file per molecule of
every cluster: its energy in the basis of the whole cluster minus its energy in its own basis, and the gradient of
that difference on all atoms of the cluster (hartree, bohr). Writes corrected copies of the clusters. Clusters with a
missing molecule are left out, never written half corrected. Files *_field.xyz are not touched.
"""

import argparse
from pathlib import Path

import numpy as np
from ase.io import read, write
from ase.units import Bohr, Hartree


def correct(atoms, corrections):
    """A copy of one cluster without superposition error; corrections: (energy, gradient) of each molecule."""
    out = atoms.copy()
    out.calc = None
    energy = sum(e for e, _ in corrections) * Hartree
    gradient = sum(np.asarray(g, dtype=float) for _, g in corrections) * Hartree / Bohr
    out.info["REF_energy"] = atoms.info["REF_energy"] - energy
    out.arrays["REF_forces"] = atoms.arrays["REF_forces"] + gradient
    out.info["counterpoise_energy"] = energy
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clusters", type=Path)
    parser.add_argument("corrections", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.resolve() == args.clusters.resolve():
        parser.error("the corrected clusters need their own folder")
    args.out.mkdir(parents=True, exist_ok=True)
    for path in sorted(args.clusters.glob("*.xyz")):
        if path.stem.endswith("_field"):
            continue
        done, change, per_molecule, frames = [], [], [], read(path, ":")
        for k, atoms in enumerate(frames):
            count = len(np.unique(atoms.arrays["molecule"]))
            files = [args.corrections / f"{path.stem}_{k}_{m:02d}.npz" for m in range(count)]
            if not all(f.exists() for f in files):
                continue
            data = [np.load(f) for f in files]
            done.append(correct(atoms, [(float(d["bsse"]), d["grad"]) for d in data]))
            change.append(done[-1].arrays["REF_forces"] - atoms.arrays["REF_forces"])
            per_molecule.append(done[-1].info["counterpoise_energy"] / count)
        if not done:
            continue
        write(args.out / path.name, done, format="extxyz")
        rms = np.sqrt(np.mean(np.concatenate(change) ** 2))
        print(f"{path.stem:20s} {len(done):3d} of {len(frames):3d} clusters, "
              f"{np.mean(per_molecule) * 96.4853:7.2f} kJ/mol per molecule, force change {1000 * rms:6.2f} meV/A")


if __name__ == "__main__":
    main()
