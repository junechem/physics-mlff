#!/usr/bin/env python3
"""Interaction energies of the full model against CCSD(T) at the basis-set limit (DES370K).

Uses dimers of two equal molecules from our own set. None of these energies is used in any training step.
Ratios are sums of the model over sums of the reference, for dimers that CCSD(T) finds bound, separately by
the closest contact over the sum of the van der Waals radii. SAPT0 of the same dimers is given for comparison.
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import torch

from physmlff.dimers import dimer, explicit_energies, interaction_energy, triplet
from physmlff.longrange import load_long_range
from physmlff.shortrange import load_fine_tuned
from physmlff.terms import free_atom
from physmlff.units import KCAL

BANDS = {"contact": (0.0, 0.9), "near": (0.9, 1.3), "separated": (1.3, np.inf)}


def network_energies(network, dimers, size, device):
    """E(AB) - E(A) - E(B) of the short-range network, for tuples (numbers, positions, n_first)."""
    from mace.tools import torch_geometric

    out = []
    for k in range(0, len(dimers), size):
        systems = [s for item in dimers[k : k + size] for s in triplet(item, network)]
        batch = next(iter(torch_geometric.dataloader.DataLoader(systems, batch_size=len(systems))))
        with torch.no_grad():
            out.append(interaction_energy(network, batch.to(device)).cpu().numpy())
    return np.concatenate(out)


def closest_contact(item):
    z, x, n = item
    radius = free_atom(z)[1].numpy()
    distance = np.linalg.norm(x[:n, None] - x[None, n:], axis=-1)
    return (distance / (radius[:n, None] + radius[None, n:])).min()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", help="short_range.pt")
    parser.add_argument("out", type=Path, help="output .json; the energies go to an .npz next to it")
    parser.add_argument("--base", required=True, help="public MACELES-OFF model file")
    parser.add_argument("--dimers", default="data/des370k_chno.npz")
    parser.add_argument("--molecules", default="data/sapt", help="folder that defines our molecules")
    parser.add_argument("--each", type=int, default=250, help="dimers per molecule, drawn at random")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    from train_induction import own_keys

    device = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.25)
    raw = np.load(args.dimers)
    data = {k: raw[k] for k in raw.files}
    network, saved = load_fine_tuned(args.model, args.base, device)
    terms = load_long_range(saved["induction"], saved["volumes"], device) if saved["induction"] else None
    names = {}
    for name, key in own_keys(args.molecules).items():
        names.setdefault(key, name)
    random, table, result = np.random.default_rng(0), [], {}
    parts = [f"sapt0_{k}" for k in ("electrostatics", "exchange", "induction", "dispersion")]
    for key, name in names.items():
        index = np.nonzero((data["keys"] == key).all(1) & (data["ccsd_t"] < 0))[0]
        if len(index) < 20:
            continue
        index = np.sort(random.permutation(index)[: args.each])
        dimers = [dimer(data, d) for d in index]
        short = network_energies(network, dimers, 16, device)
        long = explicit_energies(terms, dimers, device) if terms else np.zeros((len(dimers), 3))
        contact = np.array([closest_contact(d) for d in dimers])
        reference = np.array([data[k][index] for k in ["ccsd_t", *parts]]).T
        rows = np.column_stack([contact, short, long, reference])
        rows[:, 1:] /= KCAL
        table.append((name, rows))
        result[name] = {}
        for band, (low, high) in BANDS.items():
            r = rows[(contact >= low) & (contact < high)]
            if len(r) < 5:
                continue
            total, exact, sapt = r[:, 1:5].sum(1), r[:, 5], r[:, 6:10].sum(1)
            result[name][band] = {
                "n": len(r),
                "mean_ccsd_t": round(float(exact.mean()), 3),
                "model": round(float(total.sum() / exact.sum()), 3),
                "model_rms_error": round(float(np.sqrt(((total - exact) ** 2).mean())), 3),
                "sapt0": round(float(sapt.sum() / exact.sum()), 3),
                "dispersion_model_over_sapt0": round(float(r[:, 4].sum() / r[:, 9].sum()), 3),
            }
        print(name, json.dumps(result[name]), flush=True)
    args.out.write_text(json.dumps(result, indent=1))
    columns = ["contact", "short_range", "coulomb", "induction", "dispersion", "ccsd_t", *parts]
    np.savez(args.out.with_suffix(".npz"), columns=columns, **dict(table))


if __name__ == "__main__":
    main()
