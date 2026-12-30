#!/usr/bin/env python3
"""Collect the neutral H, C, N, O dimers of DES370K: CCSD(T) interaction energies and SAPT0 components.

Reads DES370K.csv directly from the zip file. Energies are converted from kcal/mol to eV. ``ccsd_t`` is
CCSD(T) at the basis-set limit (the column cbs_CCSD(T)_all). Atoms of the first monomer come first.
"""

import argparse
import csv
import io
import zipfile
from pathlib import Path

import numpy as np
from ase.data import atomic_numbers

from physmlff.conformations import molecule_key
from physmlff.topology import find_bonds, molecule_index
from physmlff.units import KCAL

ALLOWED = {"H", "C", "N", "O"}
SAPT = {
    "electrostatics": ("sapt_es",),
    "exchange": ("sapt_ex",),
    "induction": ("sapt_ind", "sapt_exind", "sapt_delta_HF"),
    "dispersion": ("sapt_disp", "sapt_exdisp_os", "sapt_exdisp_ss"),
}


def rows(path):
    with zipfile.ZipFile(path) as archive, archive.open("DES370K.csv") as file:
        yield from csv.DictReader(io.TextIOWrapper(file, "utf-8"))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path, help="DES370K.zip")
    parser.add_argument("out", type=Path, help="output .npz")
    args = parser.parse_args()
    out = {k: [] for k in ("numbers", "positions", "n_first", "ccsd_t", "keys", "names", "group")}
    out |= {f"sapt0_{k}": [] for k in SAPT}
    count = {"read": 0, "charged or other elements": 0, "bonds unclear": 0, "incomplete": 0, "kept": 0}
    size = []
    for row in rows(args.source):
        count["read"] += 1
        elements = row["elements"].split()
        if int(row["charge0"]) or int(row["charge1"]) or not ALLOWED.issuperset(elements):
            count["charged or other elements"] += 1
            continue
        needed = ["cbs_CCSD(T)_all", *[c for columns in SAPT.values() for c in columns]]
        if any(row[c] in ("", "nan") for c in needed):
            count["incomplete"] += 1
            continue
        z = np.array([atomic_numbers[e] for e in elements])
        x = np.array(row["xyz"].split(), dtype=float).reshape(-1, 3)
        first = int(row["natoms0"])
        parts = [(z[:first], x[:first]), (z[first:], x[first:])]
        bonds = [find_bonds(*p) for p in parts]
        if any(molecule_index(len(p[0]), b).max() for p, b in zip(parts, bonds, strict=True)):
            count["bonds unclear"] += 1
            continue
        count["kept"] += 1
        out["numbers"].append(z.astype(np.uint8))
        out["positions"].append(x.astype(np.float32))
        out["n_first"].append(first)
        out["ccsd_t"].append(float(row["cbs_CCSD(T)_all"]) * KCAL)
        out["keys"].append([molecule_key(p[0], b) for p, b in zip(parts, bonds, strict=True)])
        out["names"].append([row["smiles0"], row["smiles1"]])
        out["group"].append(row["group_orig"])
        for name, columns in SAPT.items():
            out[f"sapt0_{name}"].append(sum(float(row[c]) for c in columns) * KCAL)
        size.append(len(z))
    arrays = {k: np.array(v) for k, v in out.items() if k not in ("numbers", "positions")}
    arrays |= {k: np.concatenate(out[k]) for k in ("numbers", "positions")}
    np.savez_compressed(args.out, start=np.cumsum([0, *size]), **arrays)
    print(count, f"{len(np.unique(arrays['keys']))} molecules")


if __name__ == "__main__":
    main()
