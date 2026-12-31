#!/usr/bin/env python3
"""Superposition error of every molecule of the vacuum clusters, one result file per molecule.

    OMP_NUM_THREADS=4 scripts/run_counterpoise.py data/clusters corrections benzene butyl_acetate

Any number of these programs can work on the same folder: each takes a molecule by creating a file in <out>/claims.
Finished molecules are skipped, so an interrupted run is continued with the same command; --release first frees the
molecules that were interrupted (only when no other program is running). scripts/apply_counterpoise.py then
corrects the labels. Files *_field.xyz are never used.
"""

import argparse
import os
import time
import traceback
from pathlib import Path

import numpy as np
from ase.io import read

from physmlff.counterpoise import Counterpoise
from physmlff.units import BOHR, HARTREE, KCAL, KJ


def tasks(folder, names):
    """Cluster by cluster, alternating between the liquids, so that every liquid has complete clusters early."""
    frames = {name: read(folder / f"{name}.xyz", ":") for name in names}
    for k in range(max(map(len, frames.values()))):
        for name in names:
            if k < len(frames[name]):
                atoms = frames[name][k]
                for m, molecule in enumerate(np.unique(atoms.arrays["molecule"])):
                    yield f"{name}_{k}_{m:02d}", atoms, np.nonzero(atoms.arrays["molecule"] == molecule)[0]


def claim(path):
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        return False
    return True


def total_force(result):
    """Length of the sum of all forces (kcal/mol/A), which should be zero."""
    return np.linalg.norm(result.gradient.sum(0)) * HARTREE / BOHR / KCAL


def solve(atoms, own, log):
    """Result for one molecule and whether it can be trusted.

    A grid point with a large weight can lie almost on the nucleus of a neighbour that has no grid of its own. The
    forces then do not add up to zero (0.39 kcal/mol/A for one benzene molecule, at most 0.03 for 3,300 others).
    Grid points on more neighbours remove the problem.
    """
    for distance in (3.3, 5.0):
        problem = Counterpoise(atoms.get_chemical_symbols(), atoms.positions, own, grid_distance=distance, log=log)
        result = problem.run()
        if max(result.last_steps) < 1e-4 and result.energy < 1e-6 and total_force(result) < 0.05:
            return result, True
        log(f"rejected with grid points up to {distance} angstrom")
    return result, False


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clusters", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("molecules", nargs="+")
    parser.add_argument("--release", action="store_true", help="free interrupted molecules")
    args = parser.parse_args()
    if any(name.endswith("_field") for name in args.molecules):
        parser.error("clusters inside external point charges are not used")
    for folder in ("claims", "logs"):
        (args.out / folder).mkdir(parents=True, exist_ok=True)
    if args.release:
        for path in (args.out / "claims").iterdir():
            if not (args.out / f"{path.name}.npz").exists():
                path.unlink()
    for name, atoms, own in tasks(args.clusters, args.molecules):
        if (args.out / f"{name}.npz").exists() or not claim(args.out / "claims" / name):
            continue
        start = time.time()
        with open(args.out / "logs" / f"{name}.log", "a", buffering=1) as log:
            try:
                result, good = solve(atoms, own, lambda s, f=log: print(s, file=f))
            except Exception as error:  # noqa: BLE001 - one failed molecule must not stop the others
                traceback.print_exc(file=log)
                print(f"{name} FAILED: {error}", flush=True)
                continue
        energy = result.energy * HARTREE / KJ
        net = total_force(result)
        np.savez(
            args.out / f"{name}{'' if good else '.bad'}.npz",
            bsse=result.energy,
            grad=result.gradient.astype(np.float32),
            own=own,
            e_own=result.energy_own_basis,
            steps=result.last_steps,
            iterations=result.iterations,
        )
        print(
            f"{name} {'ok' if good else 'BAD'} {energy:.4f} kJ/mol, sum of forces {net:.3f} kcal/mol/A, "
            f"{time.time() - start:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
