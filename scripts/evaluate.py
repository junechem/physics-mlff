#!/usr/bin/env python3
"""All tests that need no simulation, the same way for every model.

MODEL is a short_range.pt, ``start`` (the public network without its charges, plus our explicit terms: where the
training begins) or ``released`` (the public model as published, with its own charges and none of our terms).

Tests: SPICE molecules of the validation split, our liquid clusters in vacuum, CCSD(T) dimers of the validation split and
of our own molecules (DES370K), and our SAPT(DFT) dimers. Clusters inside external point charges are not used.
"""

import argparse
import json
import warnings
from pathlib import Path

import h5py
import numpy as np
import torch
from ase import Atoms
from ase.io import read
from check_dimers import BANDS, closest_contact
from train_combined import Trainer, load_spice, molecule_keys
from train_short_range import explicit

from physmlff.dimers import dimer, explicit_energies, load_dimers
from physmlff.longrange import load_long_range
from physmlff.shortrange import graph, load_base, load_fine_tuned
from physmlff.systems import evaluate, fill, from_list
from physmlff.units import KCAL, KJ


class Model:
    """Energies (eV, without isolated atoms) and forces of lists of systems (numbers, positions, molecule)."""

    def __init__(self, name, args, device):
        self.name, self.device, self.cluster_head = name, device, args.cluster_head
        self.network, self.atomic = load_base(args.base, device, fast=name != "released", own_charges=name == "released")
        if name not in ("start", "released"):
            self.network = load_fine_tuned(name, args.base, device)[0]
        self.terms = None if name == "released" else load_long_range(args.induction, args.volumes, device)
        self.trainer = Trainer(self.network, 1300, 30000, device)

    def network_only(self, items, forces=True):
        out_e, out_f = [], []
        if self.name == "released":
            from mace.tools import torch_geometric

            atoms, start = np.array([len(z) for z, _, _ in items]), 0
            while start < len(items):
                end = max(start + 1, start + int((np.cumsum(atoms[start : start + 600]) <= 600).sum()))
                systems = [graph(Atoms(z, x), self.network) for z, x, _ in items[start:end]]
                start = end
                loader = torch_geometric.dataloader.DataLoader(systems, batch_size=len(systems))
                batch = next(iter(loader)).to(self.device)
                with torch.set_grad_enabled(forces):
                    out = self.network(batch.to_dict(), training=False, compute_force=forces)
                out_e.append(out["energy"].detach().double().cpu().numpy())
                if forces:
                    out_f.append(out["forces"].detach().cpu().numpy())
        else:
            data = from_list(
                [(z, x, m, 0.0, np.zeros_like(x), 1.0, np.ones(len(z))) for z, x, m in items],
                self.trainer.cutoff,
                self.device,
            )
            data.cluster_head = self.cluster_head
            start, order = 0, np.arange(len(items))
            while start < len(items):
                end = fill(order, data.atoms, data.edges, 1298, 30000, start)
                energy, force = evaluate(self.network, self.trainer.batch([(data, order[start:end])]), forces=forces)
                out_e.append(energy.detach().cpu().numpy())
                if forces:
                    out_f.append(force.detach().cpu().numpy())
                start = end
        sizes = np.cumsum([len(z) for z, _, _ in items])[:-1]
        return np.concatenate(out_e), np.split(np.concatenate(out_f), sizes) if forces else None

    def interaction(self, dimers):
        """Interaction energies (kcal/mol) of tuples (numbers, positions, size of the first molecule)."""
        items = []
        for z, x, n in dimers:
            items += [(a, b, np.zeros(len(a), dtype=int)) for a, b in ((z, x), (z[:n], x[:n]), (z[n:], x[n:]))]
        e = self.network_only(items, forces=False)[0].reshape(-1, 3)
        e = e[:, 0] - e[:, 1] - e[:, 2]
        if self.terms is not None:
            e = e + explicit_energies(self.terms, dimers, self.device).sum(1)
        return e / KCAL


def force_errors(predicted, reference, molecules):
    """Root-mean-square errors (meV/A) of the atomic forces and of the net forces on molecules."""
    atom, net = [], []
    for f, r, m in zip(predicted, reference, molecules, strict=True):
        d = f - r
        atom.append((d**2).mean())
        if m.max() > 0:
            net.append(np.mean([d[m == k].sum(0) ** 2 for k in range(m.max() + 1)]))
    result = {"n": len(atom), "force_mev_a": round(1000 * float(np.sqrt(np.mean(atom))), 1)}
    return result | ({"molecule_force_mev_a": round(1000 * float(np.sqrt(np.mean(net))), 1)} if net else {})


def inward_pull(forces, positions, molecules):
    """Sum over molecules of centre times net force, per molecule (kcal/mol); negative: pulled together.

    It acts on the density of a liquid like an outside pressure. An error with the same direction in every molecule
    shows here, while it partly cancels in the net forces.
    """
    count = molecules.max() + 1
    centre = np.array([positions[molecules == k].mean(0) for k in range(count)])
    net = np.array([forces[molecules == k].sum(0) for k in range(count)])
    return float(((centre - centre.mean(0)) * net).sum()) / count / KCAL


def spice_sets(args, names):
    """Validation systems of SPICE by kind, and those of our own molecules, with raw and with reduced targets."""
    left_out = [names[n] for n in args.leave_out]
    data, _, checks, info = load_spice(
        args.spice, args.spice_rest, left_out, args.induction, args.volumes, 10.0, "cpu"
    )
    c, ours, random = data.conformations, set(names.values()), np.random.default_rng(0)
    entry = c.entry.numpy()
    for label, size in (("our molecules, single", 1), ("our molecules, dimers", 2)):
        chosen = [k for k, v in enumerate(info["keys"]) if len(v) == size and set(v) <= ours]
        index = np.nonzero(np.isin(entry, chosen) & info["good"])[0]
        checks[label] = np.sort(random.permutation(index)[:1000])
    sets = {}
    with h5py.File(args.spice) as f:
        for label, index in checks.items():
            rows = []
            for i in index:
                k, p = entry[i], int(c.position_start[i])
                atoms = slice(int(c.atom_start[k]), int(c.atom_start[k + 1]))
                z, m = c.numbers[atoms].numpy(), c.molecule[atoms].numpy()
                own = slice(p, p + len(z))
                x, force = f["positions"][own].astype(float), f["forces"][own]
                rows.append(((z, x, m), f["energy"][i], force, float(data.energy[i]), data.forces[own].numpy()))
            sets[label] = rows, entry[index]
    return sets


def check_spice(model, sets):
    result = {}
    for label, (rows, entry) in sets.items():
        items, raw_e, raw_f, rest_e, rest_f = zip(*rows, strict=True)
        # The targets of our models have the explicit terms subtracted already.
        target_e, target_f = (raw_e, raw_f) if model.terms is None else (rest_e, rest_f)
        e, f = model.network_only(items)
        d = e - np.array(target_e) + [sum(model.atomic[int(a)] for a in z) for z, _, _ in items]
        _, group = np.unique(entry, return_inverse=True)
        d = d - (np.bincount(group, d) / np.bincount(group))[group]
        result[label] = force_errors(f, target_f, [m for _, _, m in items])
        result[label]["conformer_kj_mol"] = round(float(np.sqrt((d**2).mean())) / KJ, 2)
    return result


def check_clusters(model, folder, left_out, every=False):
    result, everything = {}, {"test": [], "left out": []}
    for path in sorted(Path(folder).glob("*.xyz")):
        if path.stem.endswith("_field"):
            continue
        frames = read(path, ":")
        if path.stem not in left_out and not every:
            frames = [a for k, a in enumerate(frames) if k % 10 == 9]
        if not frames:
            continue
        items = [(a.numbers, a.positions, a.arrays["molecule"].astype(int)) for a in frames]
        f = model.network_only(items)[1]
        if model.terms is not None:
            f = [a + explicit(model.terms, b)[1] for a, b in zip(f, frames, strict=True)]
        rows = [f, [a.arrays["REF_forces"] for a in frames], [m for _, _, m in items]]
        result[path.stem] = force_errors(*rows)
        for label, forces in zip(("model", "labels"), rows, strict=False):
            pull = [inward_pull(g, x, m) for g, (_, x, m) in zip(forces, items, strict=True)]
            result[path.stem][f"pull_{label}_kcal"] = round(float(np.mean(pull)), 2)
        everything["left out" if path.stem in left_out else "test"].append(rows)
    for label, rows in everything.items():
        if rows:
            joined = [[x for part in column for x in part] for column in zip(*rows, strict=True)]
            label = "training and test" if every and label == "test" else label
            result[f"all, {label}"] = force_errors(*joined)
    return result


def ratio(model, reference):
    error = float(np.sqrt(((model - reference) ** 2).mean()))
    return {
        "n": len(model),
        "ratio": round(float(model.sum() / reference.sum()), 3),
        "rms_error_kcal": round(error, 3),
    }


def check_ccsd_t(model, path, names, each=250):
    data, (_, valid) = load_dimers(path, list(names.values()), 12000)
    reference = data["ccsd_t"][valid] / KCAL
    miss = (model.interaction([dimer(data, d) for d in valid]) - reference) / (1 + np.abs(reference) / 3)
    result = {"validation, weighted rms (kcal/mol)": round(float(np.sqrt((miss**2).mean())), 3)}
    seen = set()
    for name, key in names.items():
        index = np.nonzero((data["keys"] == key).all(1) & (data["ccsd_t"] < 0))[0]
        if len(index) < 20 or key in seen:
            continue
        seen.add(key)
        index = np.sort(np.random.default_rng(0).permutation(index)[:each])  # the same for every model
        reference, dimers = data["ccsd_t"][index] / KCAL, [dimer(data, d) for d in index]
        energy, contact = model.interaction(dimers), np.array([closest_contact(d) for d in dimers])
        result[name] = {}
        for band, (low, high) in BANDS.items():
            use = (contact >= low) & (contact < high)
            if use.sum() >= 5:
                result[name][band] = ratio(energy[use], reference[use])
    return result


def check_sapt(model, folder):
    result = {}
    for path in sorted(Path(folder).glob("*.xyz")):
        frames = read(path, ":")
        n = [int((a.arrays["molecule"] == 0).sum()) for a in frames]
        energy = model.interaction([(a.numbers, a.positions, k) for a, k in zip(frames, n, strict=True)])
        reference = np.array([a.info["sapt_total"] for a in frames]) / KCAL
        kind = np.array([a.info["set"] for a in frames])
        result[path.stem] = {k: ratio(energy[kind == k], reference[kind == k]) for k in ("close", "far")}
    return result


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model")
    parser.add_argument("out", type=Path, help="output .json")
    parser.add_argument("--base", required=True, help="public MACELES-OFF model file")
    parser.add_argument("--induction", required=True)
    parser.add_argument("--volumes", required=True)
    parser.add_argument("--spice", default="data/spice_chno.h5")
    parser.add_argument("--spice-rest", default="data/spice_rest.h5")
    parser.add_argument("--clusters", default="data/clusters")
    parser.add_argument("--dimers", default="data/sapt")
    parser.add_argument("--ccsd-t", default="data/des370k_chno.npz")
    parser.add_argument("--cluster-head", action="store_true", help="use the head for the level of our clusters")
    parser.add_argument("--all-clusters", action="store_true", help="also the clusters of the training split")
    parser.add_argument("--only", nargs="*", help="run only these checks: clusters, sapt_dft, ccsd_t, spice")
    parser.add_argument("--leave-out", nargs="*", default=["toluene", "methyl_propanoate"])
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    torch.cuda.set_per_process_memory_fraction(0.3)  # the card is shared with other programs
    names = molecule_keys(args.dimers)
    model = Model(args.model, args, "cuda")
    result = {"model": args.model}
    for label, check in (
        ("clusters", lambda: check_clusters(model, args.clusters, args.leave_out, args.all_clusters)),
        ("sapt_dft", lambda: check_sapt(model, args.dimers)),
        ("ccsd_t", lambda: check_ccsd_t(model, args.ccsd_t, names)),
        ("spice", lambda: check_spice(model, spice_sets(args, names))),
    ):
        if args.only and label not in args.only:
            continue
        result[label] = check()
        print(label, json.dumps(result[label]), flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
