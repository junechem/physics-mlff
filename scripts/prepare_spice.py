#!/usr/bin/env python3
"""What the explicit terms leave over of the SPICE 2 energies and forces, as training data for the network.

Coulomb, induction and dispersion act between molecules only, so nothing changes for single molecules. Also stores
the number of ordered atom pairs within the network's cutoff, which is needed to build batches of a fixed size.
The output belongs to the two fitted files it was made with; their names are stored in it.
"""

import argparse
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from physmlff.conformations import Conformations
from physmlff.longrange import load_long_range


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("spice", type=Path, help="output of scripts/import_spice.py")
    parser.add_argument("out", type=Path, help="output HDF5 file")
    parser.add_argument("--induction", required=True, help="induction.pt of the fitted charges")
    parser.add_argument("--volumes", required=True, help="volumes_sapt_dft.pt of the fitted dispersion")
    parser.add_argument("--cutoff", type=float, default=4.5, help="of the network, in A")
    parser.add_argument("--pairs", type=int, default=80000, help="atom pairs per batch")
    args = parser.parse_args()
    device = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.35)  # the card is shared with other programs
    terms = load_long_range(args.induction, args.volumes, device)
    with h5py.File(args.spice) as f:
        fields = ("numbers", "atom_start", "bonds", "bond_start", "entry", "position_start", "positions", "molecule")
        raw = {k: f[k][()] for k in (*fields, "energy", "forces")}
    data = Conformations(*(raw[k] for k in fields), device=device)
    size = np.diff(raw["position_start"])
    several = np.maximum.reduceat(raw["molecule"], raw["atom_start"][:-1])[raw["entry"]] > 0
    explicit = np.zeros((len(size), 3))
    explicit_forces = np.zeros_like(raw["forces"])
    edges = np.zeros(len(size), dtype=np.int32)
    order = np.argsort(size, kind="stable")
    begin, start, said = time.time(), 0, 0.0
    while start < len(order):
        n = int(size[order[start]])
        n = int(size[order[min(start + max(1, args.pairs // n**2), len(order)) - 1]])  # largest of the batch
        index = np.sort(order[start : start + max(1, args.pairs // n**2)])
        start += len(index)
        x, z, pairs, bonds, owner = data.batch(torch.as_tensor(index, device=device))
        near = (x[pairs[0]] - x[pairs[1]]).square().sum(1) < args.cutoff**2
        edges[index] = 2 * torch.bincount(owner[pairs[0][near]], minlength=len(index)).cpu().numpy()
        if several[index].any():
            inside, between = data.split_pairs(torch.as_tensor(index, device=device), pairs)
            x = x.double().requires_grad_()
            with torch.enable_grad():
                energy = terms.batched(x, z, inside, between, bonds, owner, len(index))
                force = -torch.autograd.grad(energy.sum(), x)[0]
            explicit[index] = energy.detach().cpu().numpy()
            first = np.repeat(raw["position_start"][index], size[index])
            within = np.arange(len(first)) - np.repeat(np.cumsum(size[index]) - size[index], size[index])
            explicit_forces[first + within] = force.cpu().numpy()
        if time.time() - said > 60:
            said = time.time()
            print(f"{start} of {len(order)}, {(said - begin) / 60:.1f} min", flush=True)
    if not (np.isfinite(explicit).all() and np.isfinite(explicit_forces).all()):
        raise RuntimeError("the explicit terms are not finite everywhere")
    with h5py.File(args.out, "w") as f:
        f["explicit"], f["edges"] = explicit, edges
        f["energy"] = raw["energy"] - explicit.sum(1)
        f["forces"] = raw["forces"] - explicit_forces
        f.attrs.update(induction=args.induction, volumes=args.volumes, cutoff=args.cutoff)
    print(f"{several.sum()} of {len(size)} conformations have more than one molecule")
    print(f"explicit forces, largest {np.abs(explicit_forces).max():.2f} eV/A; {time.time() - begin:.0f} s")


if __name__ == "__main__":
    main()
