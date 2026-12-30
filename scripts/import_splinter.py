#!/usr/bin/env python3
"""Collect the neutral H, C, N, O dimers of the Splinter set into one compact file.

Reads the dimerpairs.*.tar.gz archives directly, without unpacking them (1.7 million small files), and writes
one .npz file. Format of the source: docs/DATA.md. Energies are converted to eV.

Arrays: ``numbers`` and ``positions`` of all atoms of all dimers in a row; ``start`` (n + 1 offsets into
them); ``n_first`` (atoms in monomer 1); ``monomers`` (n, 2), an index into ``monomer_names``; ``origin`` (n), an
index into ``origin_names``; ``energies`` (n, 4 levels, 5 components), see ``levels`` and ``components``.
"""

import argparse
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from physmlff.units import KCAL

ELEMENTS = {"H": 1, "C": 6, "N": 7, "O": 8}
LEVELS = ["jun", "jun_scaled", "aug", "aug_scaled"]
COMPONENTS = ["total", "electrostatics", "exchange", "induction", "dispersion"]
ORIGINS = ["random", "opt_raw", "opt_perturb"]


def read_archive(path):
    """All wanted dimers of one archive, and the number of dimer files seen."""
    seen, dimers = 0, []
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if not member.name.endswith(".xyz"):
                continue
            seen += 1
            _, pair, origin, *_ = member.name.split("/")
            lines = archive.extractfile(member).read().decode().split("\n")
            title = lines[1].split(",")
            if title[2:4] != ["0", "0"]:
                continue
            n = int(lines[0])
            atoms = [line.split() for line in lines[2 : 2 + n]]
            if not all(a[0] in ELEMENTS for a in atoms):
                continue
            numbers = np.array([ELEMENTS[a[0]] for a in atoms], dtype=np.uint8)
            positions = np.array([a[1:4] for a in atoms], dtype=np.float64).astype(np.float32)
            energies = np.array(title[4:24], dtype=np.float64)
            dimers.append((pair, ORIGINS.index(origin), int(title[24]), numbers, positions, energies))
    return seen, dimers


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path, help="folder with dimerpairs.*.tar.gz")
    parser.add_argument("out", type=Path, help="output .npz file")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    archives = sorted(args.source.glob("dimerpairs.*.tar.gz"), key=lambda p: -p.stat().st_size)
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(read_archive, archives))
    dimers = sorted((d for _, part in results for d in part), key=lambda d: (d[0], d[1]))
    pairs = [d[0].split("_") for d in dimers]
    if any(len(p) != 2 for p in pairs):
        raise ValueError("a folder name does not consist of two monomer names")
    names, index = np.unique(np.array(pairs), return_inverse=True)
    energies = np.stack([d[5] for d in dimers]).reshape(-1, len(LEVELS), len(COMPONENTS)) * KCAL
    mismatch = np.abs(energies[..., 1:].sum(-1) - energies[..., 0]).max()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        numbers=np.concatenate([d[3] for d in dimers]),
        positions=np.concatenate([d[4] for d in dimers]),
        start=np.cumsum([0] + [len(d[3]) for d in dimers]),
        n_first=np.array([d[2] for d in dimers]),
        monomers=index.reshape(-1, 2),
        monomer_names=names,
        origin=np.array([d[1] for d in dimers]),
        origin_names=ORIGINS,
        energies=energies,
        levels=LEVELS,
        components=COMPONENTS,
    )
    print(f"{sum(seen for seen, _ in results)} dimers read, {len(dimers)} neutral H, C, N, O dimers kept")
    print(f"{len(names)} monomers; largest difference between a total and its parts: {mismatch:.1e} eV")


if __name__ == "__main__":
    main()
