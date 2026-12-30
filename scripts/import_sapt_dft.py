#!/usr/bin/env python3
"""Collect Psi4 SAPT(DFT) dimer calculations into one extended XYZ file per molecule.

Reads <source>/<molecule>/08_qm/{sapt,sapt_close2}/*/{input.dat,output.dat} and writes <out>/<molecule>.xyz.
Each dimer carries its electrostatics, exchange, induction, dispersion and total interaction energy in eV,
and its set: "far" (separated pairs) or "close" (contact pairs).
"""

import argparse
import re
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write

from physmlff.units import HARTREE

COMPONENTS = {
    "electrostatics": "Electrostatics",
    "exchange": "Exchange",
    "induction": "Induction",
    "dispersion": "Dispersion",
    "total": r"Total SAPT\(DFT\)",
}


def read_dimer(job, kind):
    """One dimer as Atoms, or None if the calculation did not finish."""
    source, output = job / "input.dat", job / "output.dat"
    if not (source.exists() and output.exists()):
        return None
    text = output.read_text(errors="replace")
    energies = {}
    for key, label in COMPONENTS.items():
        found = re.findall(rf"^\s+{label}\s+(-?\d+\.\d+) \[mEh\]", text, re.MULTILINE)
        if not found:
            return None
        energies[key] = float(found[-1]) * 1e-3 * HARTREE
    parts = sum(v for k, v in energies.items() if k != "total")
    if abs(parts - energies["total"]) > 1e-5:
        raise ValueError(f"{job}: components sum to {parts} eV, total is {energies['total']} eV")
    block = re.search(r"molecule\s+\w*\s*\{(.*?)\}", source.read_text(), re.DOTALL).group(1)
    symbols, x, molecule = [], [], []
    for index, part in enumerate(block.split("--")):
        for s, *r in re.findall(r"^\s*([A-Z][a-z]?)\s+(-?\d\S*)\s+(-?\d\S*)\s+(-?\d\S*)\s*$", part, re.MULTILINE):
            symbols.append(s)
            x.append([float(v) for v in r])
            molecule.append(index)
    atoms = Atoms(symbols, positions=x)
    atoms.arrays["molecule"] = np.array(molecule)
    atoms.info.update({f"sapt_{k}": v for k, v in energies.items()}, set=kind, config=job.name)
    return atoms


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("molecules", nargs="+")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.molecules:
        dimers, skipped = [], 0
        for folder, kind in (("sapt", "far"), ("sapt_close2", "close")):
            jobs = [d for d in sorted((args.source / name / "08_qm" / folder).glob("*")) if (d / "input.dat").exists()]
            read = [read_dimer(d, kind) for d in jobs]
            dimers += [d for d in read if d is not None]
            skipped += sum(d is None for d in read)
        write(args.out / f"{name}.xyz", dimers, format="extxyz")
        count = {k: sum(d.info["set"] == k for d in dimers) for k in ("far", "close")}
        print(f"{name:20s} far {count['far']:3d}  close {count['close']:3d}  unfinished {skipped}")


if __name__ == "__main__":
    main()
