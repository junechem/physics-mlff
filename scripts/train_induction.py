#!/usr/bin/env python3
"""Fit gas-phase and induced charges together (docs/DESIGN.md, training steps 1 and 2).

Training data: dipoles and quadrupoles of single molecules and of dimers (SPICE 2), and optionally SAPT0
induction energies (Splinter). SPICE has no dipoles of the separated monomers of its dimers, so the
gas-phase part and the induced part are fitted in one go; dimers far apart fix the first one.

The split is by molecule and the same in all data sets. Our own molecules are always held out. The checks at
the end use data that played no part in the fit: dimers with an unseen molecule, the total dipoles of our
liquid clusters (in vacuum and inside external point charges) and SAPT(DFT) induction energies.
"""

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from ase.data import covalent_radii
from ase.io import read

from physmlff.charges import multipoles
from physmlff.conformations import Conformations, molecule_key, pairs_in_blocks, split_by_key
from physmlff.induction import InductionNetwork, external_potential
from physmlff.terms import free_atom, intermolecular_pairs
from physmlff.topology import find_bonds, molecule_index
from physmlff.units import KCAL

DEBYE = 0.2081943  # e angstrom


def tensor(a, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(a), dtype=dtype, device=device)


def closest_contact(data, index, size=2048):
    """Smallest distance between atoms of different molecules, over the sum of their free-atom radii."""
    out = []
    for part in index.split(size):
        x, z, pairs, _, owner = data.batch(part)
        i, j = data.split_pairs(part, pairs)[1]
        radius = free_atom(z)[1].to(x)
        ratio = (x[i] - x[j]).norm(dim=1) / (radius[i] + radius[j])
        out.append(x.new_full((len(part),), torch.inf).scatter_reduce(0, owner[i], ratio, "amin"))
    return torch.cat(out)


def load_spice(path, device):
    """Single molecules and dimers of small molecules, their multipoles, and their keys."""
    with h5py.File(path, "r") as f:
        subset, keys = f["subset"].asstr()[()], f["keys"].asstr()[()]
        n_molecules = np.array([k.count(",") + 1 for k in keys])
        names = ("numbers", "atom_start", "bonds", "bond_start", "entry", "position_start", "molecule")
        data = Conformations(**{k: f[k][()] for k in names}, positions=f["positions"][()], device=device)
        target = tensor(f["dipole"][()], device), tensor(f["quadrupole"][()], device)
    small_dimer = (n_molecules == 2) & np.array(["DES370K" in s for s in subset])
    return data, target, keys, n_molecules == 1, small_dimer


def load_splinter(path, device, level="aug"):
    """Splinter dimers as conformations of their own, induction energies (eV) and the keys of the monomers.

    In the random dimers every atom was displaced, so bonds come from the median geometry of all copies of a
    monomer. The optimized dimers are not distorted, but the same monomer appears with different atom orders:
    each of them gets its bonds from its own geometry.
    """
    raw = np.load(path)
    numbers, x, start, n_first = (raw[k] for k in ("numbers", "positions", "start", "n_first"))
    level, part = list(raw["levels"]).index(level), list(raw["components"])
    energies = raw["energies"][:, level]
    begin = np.stack([start[:-1], start[:-1] + n_first], 1)
    end = np.stack([start[:-1] + n_first, start[1:]], 1)
    groups = {}
    displaced = raw["origin"] == list(raw["origin_names"]).index("random")
    for d, monomers in enumerate(raw["monomers"]):
        for side in (0, 1):
            elements = numbers[begin[d, side] : end[d, side]].tobytes()
            groups.setdefault((monomers[side], -1 if displaced[d] else d, elements), []).append((d, side))
    bonds = np.empty((len(n_first), 2), dtype=object)
    keys = np.empty((len(n_first), 2), dtype=object)
    for (_, _, elements), members in groups.items():
        z = np.frombuffer(elements, dtype=numbers.dtype).astype(int)
        some = members[:: max(1, len(members) // 200)]
        geometry = np.array([x[begin[d, s] : end[d, s]] for d, s in some])
        distance = np.median(np.linalg.norm(geometry[:, :, None] - geometry[:, None], axis=-1), axis=0)
        own = bonds_from_distances(z, distance)
        if molecule_index(len(z), own).max() != 0:
            raise ValueError("a monomer falls apart: bonds not recognized")
        key = molecule_key(z, own)
        for d, s in members:
            bonds[d, s], keys[d, s] = own + (s * n_first[d]), key
    n_bonds = np.array([len(a) + len(b) for a, b in bonds])
    size = np.diff(start)
    second = np.arange(len(numbers)) - np.repeat(start[:-1], size) >= np.repeat(n_first, size)
    data = Conformations(
        numbers,
        start,
        np.concatenate([b for pair in bonds for b in pair]),
        np.cumsum([0, *n_bonds]),
        np.arange(len(n_first)),
        start,
        x.astype(np.float32),
        molecule=second,
        device=device,
    )
    total, induction = energies[:, part.index("total")], energies[:, part.index("induction")]
    return data, tensor(induction, device), tensor(total, device), np.array([",".join(k) for k in keys])


def bonds_from_distances(numbers, distance, tolerance=1.25):
    """Bonded pairs (i < j), by the rule of ``topology.find_bonds``."""
    radii = covalent_radii[numbers]
    i, j = np.nonzero(np.triu(distance < tolerance * (radii[:, None] + radii[None]), k=1))
    return np.stack([i, j], axis=1)


def split_entries(keys, held_out):
    """An entry belongs to the most held-out of its molecules."""
    parts = [k.split(",") for k in keys]
    flat = split_by_key([k for p in parts for k in p], held_out=held_out)
    return np.maximum.reduceat(flat, np.cumsum([0] + [len(p) for p in parts[:-1]]))


def evaluate(model, data, index, iterations=5):
    """Model output for some conformations, with the conformation of every atom and bond.

    Five iterations leave an error far below that of the model, in dimers and in clusters.
    """
    x, z, pairs, bonds, owner = data.batch(index)
    inside, between = data.split_pairs(index, pairs)
    return x, model(x, z, inside, bonds, between, iterations=iterations), owner, owner[bonds[:, 0]]


def total_multipoles(x, out, owner, n):
    """Dipole and traceless quadrupole of gas-phase plus induced charges and atomic dipoles."""
    dipole, quadrupole = multipoles(x, out.charges + out.induced_charges, owner, n)
    if out.dipoles is not None:
        dipole = dipole.index_add(0, owner, out.dipoles)
        second = out.dipoles[:, :, None] * x[:, None, :]
        second = second + second.transpose(1, 2)
        second = second - second.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * torch.eye(3).to(x)
        quadrupole = quadrupole.index_add(0, owner, second)
    return dipole, quadrupole


def induction_energy(out, owner, bond_owner, n):
    zero = out.charges.new_zeros(n)
    return zero.index_add(0, bond_owner, out.bond_energy).index_add(0, owner, out.atom_energy)


@torch.no_grad()
def multipole_errors(model, data, target, index, size=512):
    """Squared errors: dipole, dipole without the induced part, quadrupole; and squared references."""
    rows = []
    for part in index.split(size):
        x, out, owner, _ = evaluate(model, data, part)
        n = len(part)
        dipole, quadrupole = total_multipoles(x, out, owner, n)
        gas, _ = multipoles(x, out.charges, owner, n)
        d, q = target[0][part], target[1][part]
        values = [(dipole - d).square().sum(1), (gas - d).square().sum(1), d.square().sum(1)]
        values += [(quadrupole - q).square().sum((1, 2)), q.square().sum((1, 2))]
        rows.append(torch.stack(values, 1))
    return torch.cat(rows)


def summary(rows):
    d, gas, d0, q, q0 = (float(v) for v in rows.double().mean(0).sqrt())
    return {
        "n": len(rows),
        "dipole_error_debye": round(d / DEBYE, 4),
        "dipole_error_without_induction": round(gas / DEBYE, 4),
        "dipole_rms_debye": round(d0 / DEBYE, 3),
        "quadrupole_relative": round(q / q0, 4),
    }


@torch.no_grad()
def predict_energy(model, data, index, size=1024):
    out = []
    for part in index.split(size):
        _, o, owner, bond_owner = evaluate(model, data, part)
        out.append(induction_energy(o, owner, bond_owner, len(part)))
    return torch.cat(out)


def compare(model, reference):
    """Slope through the origin, relative root-mean-square error, and ratio of the sums."""
    m, r = np.asarray(model, dtype=float), np.asarray(reference, dtype=float)
    return {
        "n": len(r),
        "sum_ratio": round(float(m.sum() / r.sum()), 3),
        "relative_rms_error": round(float(np.sqrt(((m - r) ** 2).mean() / (r**2).mean())), 3),
        "correlation": round(float(np.corrcoef(m, r)[0, 1]), 3) if len(r) > 2 else None,
    }


def rms(vectors):
    """Root-mean-square length of dipoles, in debye."""
    return round(float(np.sqrt((vectors**2).sum(1).mean())) / DEBYE, 3)


@torch.no_grad()
def own_checks(model, clusters, sapt, device):
    """Induced dipoles of our clusters and SAPT(DFT) induction energies of our dimers."""

    def run(atoms, external=None):
        owner = np.asarray(atoms.arrays["molecule"])
        bonds = find_bonds(atoms.numbers, atoms.positions)
        x = tensor(atoms.positions - atoms.positions.mean(0), device, torch.float64)
        i, j = pairs_in_blocks(torch.tensor([len(atoms)], device=device))
        m = tensor(owner, device, torch.long)
        same = m[i] == m[j]
        if external is not None:
            sites = tensor(external[:, 1:] - atoms.positions.mean(0), device, torch.float64)
            external = external_potential(x, tensor(external[:, 0], device, torch.float64), sites)
        z, b = tensor(atoms.numbers, device, torch.long), tensor(bonds, device, torch.long)
        return x, model(x, z, (i[same], j[same]), b, intermolecular_pairs(m), external, iterations=15)

    model = model.double()
    result = {"clusters": {}, "clusters_in_field": {}, "sapt_dft": {}}
    for path in sorted(Path(clusters).glob("*.xyz")):
        name, in_field = path.stem.removesuffix("_field"), path.stem.endswith("_field")
        charges = np.load(path.with_suffix(".npz")) if in_field else None
        reference, gas, total = [], [], []
        for atoms in read(path, ":"):
            x, out = run(atoms, charges[atoms.info["config"]] if in_field else None)
            mu = (out.charges[:, None] * x).sum(0)
            change = (out.induced_charges[:, None] * x).sum(0)
            change = change + (out.dipoles.sum(0) if out.dipoles is not None else 0)
            reference.append(atoms.info["REF_dipole"])
            gas.append(mu.cpu().numpy())
            total.append((mu + change).cpu().numpy())
        r, g, t = (np.array(a) for a in (reference, gas, total))
        result["clusters_in_field" if in_field else "clusters"][name] = {
            "n": len(r),
            "dipole_rms_debye": rms(r),
            "error_without_induction": rms(g - r),
            "error": rms(t - r),
            "induced_reference": rms(r - g),
            "induced_slope": round(float(((t - g) * (r - g)).sum() / ((r - g) ** 2).sum()), 3),
        }
    for path in sorted(Path(sapt).glob("*.xyz")):
        rows = {"far": [], "close": []}
        for atoms in read(path, ":"):
            _, out = run(atoms)
            energy = float(out.bond_energy.sum() + out.atom_energy.sum())
            rows[atoms.info["set"]].append((energy / KCAL, atoms.info["sapt_induction"] / KCAL))
        result["sapt_dft"][path.stem] = {k: compare(*np.array(v).T) for k, v in rows.items()}
    model.float()
    return result


def own_keys(folder):
    """Keys of the molecules in our own SAPT(DFT) files."""
    keys = {}
    for path in sorted(Path(folder).glob("*.xyz")):
        first = read(path, 0)
        one = first[first.arrays["molecule"] == 0]
        keys[path.stem] = molecule_key(one.numbers, find_bonds(one.numbers, one.positions))
    return keys


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("out", type=Path, help="folder for the model and the results")
    parser.add_argument("--form", choices=("response", "network"), default="response")
    parser.add_argument("--atomic-dipoles", action="store_true")
    parser.add_argument("--spice", default="data/spice_chno.h5")
    parser.add_argument("--splinter", default="data/splinter_chno.npz")
    parser.add_argument("--clusters", default="data/clusters")
    parser.add_argument("--own", default="data/sapt")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--singles", type=int, default=64, help="single molecules per batch")
    parser.add_argument("--dimers", type=int, default=192, help="SPICE dimers per batch")
    parser.add_argument("--energy", type=float, default=0.0, help="weight of the induction energies")
    parser.add_argument(
        "--energy-contact",
        type=float,
        default=0.9,
        help="use energies only of dimers with a closest contact above this, over vdW radii: closer in, "
        "SAPT induction also contains charge transfer, which this form does not describe",
    )
    parser.add_argument("--rate", type=float, default=2e-3)
    parser.add_argument("--quadrupole", type=float, default=0.2, help="weight relative to the dipole")
    parser.add_argument("--penalty", type=float, default=1e-3, help="on the mean squared increment")
    parser.add_argument("--contact", type=float, default=0.55, help="closest contact allowed, over vdW radii")
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    dev = args.device
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.45)  # the card is shared with other programs

    names = own_keys(args.own)
    data, target, keys, single, dimer = load_spice(args.spice, dev)
    split = split_entries(keys, names.values())
    entry = data.entry.cpu().numpy()

    def choose(kind, s):
        return tensor(np.nonzero((kind & (split == s))[entry])[0], dev, torch.long)

    singles, dimers = [choose(single, s) for s in range(3)], [choose(dimer, s) for s in range(3)]
    contact = data.entry.new_zeros(len(data), dtype=torch.float32)
    every = torch.cat(dimers)
    contact[every] = closest_contact(data, every)
    dimers = [d[contact[d] > args.contact] for d in dimers]
    print("single molecules (train, validation, test):", [len(s) for s in singles])
    print("dimers:", [len(d) for d in dimers], f"of {len(every)} before the contact limit")

    energy_data, reference, total, dimer_keys = load_splinter(args.splinter, dev)
    where = split_entries(dimer_keys, names.values())
    low = (total < 5 / 23.0605).cpu().numpy()
    splinter = [tensor(np.nonzero(low & (where == s))[0], dev, torch.long) for s in range(3)]
    distance = [closest_contact(energy_data, s) for s in splinter]
    splinter[:2] = [s[d > args.energy_contact] for s, d in zip(splinter[:2], distance[:2], strict=True)]
    print("Splinter dimers:", [len(s) for s in splinter], flush=True)

    model = InductionNetwork(args.form, args.atomic_dipoles, args.channels, args.layers).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.rate)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.rate, total_steps=args.steps, pct_start=0.05
    )
    atoms = data.atom_start[1:] - data.atom_start[:-1]

    def pick(index, n):
        return index[torch.randint(len(index), (n,), device=dev)]

    def multipole_loss(index):
        x, out, owner, _ = evaluate(model, data, index)
        dipole, quadrupole = total_multipoles(x, out, owner, len(index))
        # Large molecules have larger errors in proportion to their size; keep them from taking over.
        weight = 20 / atoms[data.entry[index]].clamp(min=20)
        loss = (weight * (dipole - target[0][index]).square().sum(1)).mean()
        loss = loss + args.quadrupole * (
            weight**2 * (quadrupole - target[1][index]).square().sum((1, 2))
        ).mean()
        return loss + args.penalty * out.increments.square().mean()

    def energy_loss(index):
        _, out, owner, bond_owner = evaluate(model, energy_data, index)
        error = (induction_energy(out, owner, bond_owner, len(index)) - reference[index]) / KCAL
        # Relative error for strong dimers, absolute error (0.1 kcal/mol) for weak ones.
        return (error / (0.1 + (reference[index] / KCAL).abs())).square().mean()

    few = [s[torch.randperm(len(s), device=dev)[:6000]] for s in (singles[1], dimers[1], splinter[1])]

    def validate():
        rows = [multipole_errors(model, data, target, f) for f in few[:2]]
        error = (predict_energy(model, energy_data, few[2]) - reference[few[2]]) / KCAL
        relative = (error / (0.1 + (reference[few[2]] / KCAL).abs())).square().mean()
        score = float(0.1 * rows[0][:, 0].mean() + rows[1][:, 0].mean() + args.energy * relative)
        return score, {"single": summary(rows[0]), "dimer": summary(rows[1]), "energy": float(relative) ** 0.5}

    best, begin = (np.inf, None), time.time()
    for step in range(1, args.steps + 1):
        loss = multipole_loss(pick(singles[0], args.singles)) + multipole_loss(pick(dimers[0], args.dimers))
        if args.energy:
            loss = loss + args.energy * energy_loss(pick(splinter[0], args.dimers))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step % max(1, args.steps // 10) == 0:
            score, text = validate()
            if score < best[0]:
                best = (score, {k: v.clone() for k, v in model.state_dict().items()})
            print(f"step {step} {time.time() - begin:.0f} s {score:.5f} {text}", flush=True)
    model.load_state_dict(best[1])
    torch.save({"state": best[1], "args": vars(args) | {"out": str(args.out)}}, args.out / "induction.pt")

    result = {"single_molecules_test": summary(multipole_errors(model, data, target, singles[2]))}
    rows, close = multipole_errors(model, data, target, dimers[2]), contact[dimers[2]]
    bands = {"contact": (0, 0.9), "near": (0.9, 1.3), "separated": (1.3, np.inf)}
    result["dimers_test"] = {k: summary(rows[(close >= a) & (close < b)]) for k, (a, b) in bands.items()}
    energy = predict_energy(model, energy_data, splinter[2])
    result["splinter_test"] = {
        k: compare(energy[m].cpu(), reference[splinter[2]][m].cpu())
        for k, (a, b) in bands.items()
        if (m := (distance[2] >= a) & (distance[2] < b)).sum() > 2
    }
    result |= own_checks(model, args.clusters, args.own, dev)
    (args.out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
