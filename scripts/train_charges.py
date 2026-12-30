#!/usr/bin/env python3
"""Fit gas-phase bond increments to dipoles and quadrupoles of single molecules (docs/DESIGN.md, step 1).

Uses the single-molecule entries of the file written by import_spice.py. The split is by molecule, and the
molecules of our own SAPT(DFT) set are always held out. Two checks follow the fit: multipoles of unseen
molecules, and the electrostatic energy of our own separated dimers, which played no part in it.
"""

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from ase.io import read

from physmlff.charges import IncrementNetwork, multipoles
from physmlff.conformations import Conformations, molecule_key, pairs_in_blocks, split_by_key
from physmlff.terms import coulomb, intermolecular_pairs
from physmlff.topology import find_bonds, molecule_index
from physmlff.units import KCAL

DEBYE = 0.2081943  # e angstrom


def own_keys(folder):
    """Keys of the molecules in our own SAPT(DFT) files."""
    keys = {}
    for path in sorted(Path(folder).glob("*.xyz")):
        first = read(path, 0)
        one = first[first.arrays["molecule"] == 0]
        keys[path.stem] = molecule_key(one.numbers, find_bonds(one.numbers, one.positions))
    return keys


def load(path, device):
    """Single molecules: conformations, their reference multipoles, and key and subset of every entry."""
    with h5py.File(path, "r") as f:
        raw = {
            k: f[k][()] for k in ("numbers", "atom_start", "bonds", "bond_start", "entry", "position_start")
        }
        positions = f["positions"][()]
        dipole, quadrupole = f["dipole"][()], f["quadrupole"][()]
        keys, subset = f["keys"].asstr()[()], f["subset"].asstr()[()]
    data = Conformations(**raw, positions=positions, device=device)
    target = tuple(torch.as_tensor(a, dtype=torch.float32, device=device) for a in (dipole, quadrupole))
    return data, target, keys, subset


def predict(model, data, index):
    x, z, inside, bonds, owner = data.batch(index)
    charges, b = model(x, z, inside, bonds)
    return *multipoles(x, charges, owner, len(index)), charges, b


@torch.no_grad()
def errors(model, data, target, index, size=512):
    """Squared errors and squared reference values of dipole and quadrupole, one row per conformation."""
    rows = []
    for part in index.split(size):
        dipole, quadrupole, *_ = predict(model, data, part)
        d, q = target[0][part], target[1][part]
        values = [(dipole - d).square().sum(1), d.square().sum(1)]
        values += [(quadrupole - q).square().sum((1, 2)), q.square().sum((1, 2))]
        rows.append(torch.stack(values, 1))
    return torch.cat(rows)


def report(rows):
    """Root-mean-square errors, and the error as a fraction of the root-mean-square value."""
    d, d0, q, q0 = (float(v) for v in rows.double().mean(0).sqrt())
    return {
        "dipole_error_debye": round(d / DEBYE, 4),
        "dipole_relative": round(d / d0, 4),
        "quadrupole_error_debye_angstrom": round(q / DEBYE, 4),
        "quadrupole_relative": round(q / q0, 4),
    }


@torch.no_grad()
def own_electrostatics(model, folder, device):
    """Coulomb energy of the predicted charges against SAPT(DFT) electrostatics, for each of our molecules."""
    result = {}
    for path in sorted(Path(folder).glob("*.xyz")):
        model_energy, reference = [], []
        for dimer in read(path, ":"):
            if dimer.info["set"] != "far":
                continue
            bonds = find_bonds(dimer.numbers, dimer.positions)
            molecule = molecule_index(len(dimer), bonds)
            size = torch.as_tensor(np.bincount(molecule), device=device)
            if not (np.diff(molecule) >= 0).all():
                raise ValueError(f"{path}: the atoms of the two molecules are mixed")
            x = torch.as_tensor(dimer.positions, dtype=torch.float32, device=device)
            z = torch.as_tensor(dimer.numbers, device=device)
            q, _ = model(x, z, pairs_in_blocks(size), torch.as_tensor(bonds, device=device))
            pairs = intermolecular_pairs(torch.as_tensor(molecule, device=device))
            model_energy.append(coulomb(x.double(), q.double(), pairs).item() / KCAL)
            reference.append(dimer.info["sapt_electrostatics"] / KCAL)
        e, r = np.array(model_energy), np.array(reference)
        result[path.stem] = {
            "rms_reference": round(float((r**2).mean() ** 0.5), 3),
            "rms_error": round(float(((e - r) ** 2).mean() ** 0.5), 3),
            "slope": round(float((e * r).sum() / (r * r).sum()), 3),
        }
    return result


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("out", type=Path, help="folder for the model and the results")
    parser.add_argument("--data", default="data/spice_chno.h5")
    parser.add_argument("--own", default="data/sapt")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--rate", type=float, default=2e-3)
    parser.add_argument("--quadrupole", type=float, default=0.2, help="weight relative to the dipole")
    parser.add_argument("--penalty", type=float, default=1e-3, help="on the mean squared increment")
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.3)  # the card is shared with other programs

    data, target, keys, _ = load(args.data, args.device)
    names = own_keys(args.own) if Path(args.own).exists() else {}
    single = np.array(["," not in k for k in keys])
    split = np.where(single, split_by_key(keys, held_out=names.values()), -1)
    entry = data.entry.cpu().numpy()
    train, valid, test = (
        torch.as_tensor(np.nonzero(split[entry] == s)[0], device=args.device) for s in range(3)
    )
    for name, index, s in (("train", train, 0), ("validation", valid, 1), ("test", test, 2)):
        print(f"{name}: {len(np.unique(keys[split == s]))} molecules, {len(index)} conformations")
    sample = valid[torch.randperm(len(valid), device=args.device)[:8000]]

    model = IncrementNetwork(args.channels, args.layers).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.rate)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.rate, total_steps=args.steps, pct_start=0.05
    )
    best, begin = (np.inf, None), time.time()
    for step in range(1, args.steps + 1):
        index = train[torch.randint(len(train), (args.batch,), device=args.device)]
        dipole, quadrupole, _, b = predict(model, data, index)
        loss = (dipole - target[0][index]).square().sum(1).mean()
        loss = loss + args.quadrupole * (quadrupole - target[1][index]).square().sum((1, 2)).mean()
        loss = loss + args.penalty * b.square().mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step % max(1, args.steps // 12) == 0:
            rows = errors(model, data, target, sample)
            score = float(rows[:, 0].mean() + args.quadrupole * rows[:, 2].mean())
            if score < best[0]:
                best = (score, {k: v.clone() for k, v in model.state_dict().items()})
            print(f"step {step} {time.time() - begin:.0f} s, validation {report(rows)}", flush=True)
    model.load_state_dict(best[1])
    torch.save({"state": best[1], "args": vars(args) | {"out": str(args.out)}}, args.out / "increments.pt")

    result = {
        "validation": report(errors(model, data, target, valid)),
        "test": report(errors(model, data, target, test)),
    }
    test_keys = keys[entry[test.cpu().numpy()]]
    rows = errors(model, data, target, test)
    result["own_molecules"] = {
        name: report(rows[torch.as_tensor(test_keys == key, device=rows.device)])
        for name, key in names.items()
        if (test_keys == key).any()
    }
    if names:
        result["own_electrostatics_separated"] = own_electrostatics(model, args.own, args.device)
    (args.out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
