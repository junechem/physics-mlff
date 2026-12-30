#!/usr/bin/env python3
"""Collect finished ORCA EnGrad jobs of molecular clusters into extended XYZ files.

Reads <source>/<molecule>/08_qm/orca/config*/job.{engrad,out,pc} and writes, per molecule,
    <out>/<molecule>.xyz        clusters in vacuum
    <out>/<molecule>_field.xyz  clusters computed inside external point charges, with <molecule>_field.npz
                                holding those charges (q, x, y, z per cluster)
Energies are in eV, forces in eV/A, dipoles in e A. Unfinished jobs are skipped and counted; nothing in
the source directory is changed.
"""

import argparse
import re
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write

from physmlff.topology import find_bonds, molecule_index
from physmlff.units import BOHR, HARTREE


def read_engrad(path):
    values = [line for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]
    n = int(values[0])
    gradient = np.array(values[2 : 2 + 3 * n], dtype=float).reshape(n, 3)
    table = np.array([line.split() for line in values[2 + 3 * n : 2 + 4 * n]], dtype=float)
    return float(values[1]) * HARTREE, -gradient * HARTREE / BOHR, table[:, 0].astype(int), table[:, 1:] * BOHR


def read_job(job):
    """One cluster as Atoms, and its external charges (n, 4); None if the job did not finish."""
    out, engrad = job / "job.out", job / "job.engrad"
    if not (out.exists() and engrad.exists()):
        return None
    text = out.read_text()
    if "ORCA TERMINATED NORMALLY" not in text or "SCF CONVERGED" not in text:
        return None
    energy, forces, numbers, x = read_engrad(engrad)
    dipole = re.findall(r"Total Dipole Moment\s*:\s*(\S+)\s+(\S+)\s+(\S+)", text)[-1]
    molecule = molecule_index(len(numbers), find_bonds(numbers, x))
    formulas = {tuple(np.sort(numbers[molecule == m])) for m in range(molecule.max() + 1)}
    if len(formulas) != 1:
        raise ValueError(f"{job}: the bond search found different molecules: {formulas}")
    atoms = Atoms(numbers, positions=x)
    atoms.arrays.update(REF_forces=forces, molecule=molecule)
    atoms.info.update(REF_energy=energy, REF_dipole=np.array(dipole, dtype=float) * BOHR, config=job.name)
    lines = (job / "job.pc").read_text().split("\n")
    return atoms, np.array([row.split() for row in lines[1 : 1 + int(lines[0])]], dtype=float).reshape(-1, 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("molecules", nargs="+")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.molecules:
        jobs = sorted((args.source / name / "08_qm/orca").glob("config*"))
        done = [r for r in map(read_job, jobs) if r is not None]
        vacuum = [a for a, charges in done if len(charges) == 0]
        field = [(a, charges) for a, charges in done if len(charges)]
        if vacuum:
            write(args.out / f"{name}.xyz", vacuum, format="extxyz")
        if field:
            write(args.out / f"{name}_field.xyz", [a for a, _ in field], format="extxyz")
            np.savez(args.out / f"{name}_field.npz", **{a.info["config"]: charges for a, charges in field})
        print(f"{name:20s} vacuum {len(vacuum):3d}  in point charges {len(field):3d}  unfinished {len(jobs) - len(done)}")


if __name__ == "__main__":
    main()
