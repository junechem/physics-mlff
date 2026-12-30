#!/usr/bin/env python3
"""Fit the short-range network to what the explicit terms leave over (docs/DESIGN.md, training step 5).

Data: our liquid clusters, energies and forces minus Coulomb, induction and dispersion between molecules. In
clusters computed inside external point charges, the interaction with those charges is part of the explicit
terms. That is a poor approximation for molecules that nearly touch a charge, so their forces are left out, and
so is the energy of the whole cluster. Molecules named with --leave-out are not trained on at all.

Checks: forces and net molecular forces on unseen clusters and unseen molecules, and the interaction energy of
our SAPT(DFT) dimers, which are never trained on. With --ccsd-t the network also learns CCSD(T) interaction
energies of small dimers (DES370K), except those with one of our own molecules. --no-long-range trains the same network on the full energies
and forces, for comparison.
"""

import argparse
import copy
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from ase.io import read

from physmlff.conformations import molecule_key
from physmlff.dimers import dimer, explicit_energies, interaction_energy, load_dimers, triplet
from physmlff.longrange import load_long_range
from physmlff.shortrange import graph, load_base
from physmlff.topology import find_bonds, molecule_index
from physmlff.units import KCAL

ELEMENTS = [1, 6, 7, 8]


def explicit(long_range, atoms, field=None):
    """Energy (eV) and forces of the explicit terms for one system."""
    device = next(long_range.parameters()).device
    bonds = find_bonds(atoms.numbers, atoms.positions)
    integers = [atoms.numbers, molecule_index(len(atoms), bonds), bonds]
    arguments = [torch.as_tensor(np.asarray(a), device=device).long() for a in integers]
    if field is not None:
        arguments += [torch.as_tensor(a, device=device).double() for a in (field[:, 1:], field[:, 0])]
    x = torch.as_tensor(atoms.positions, device=device).double()
    energy, forces, _ = long_range.energy_and_forces(x, *arguments)
    return energy.item(), forces.cpu().numpy()


def load_clusters(folder, model, atomic, long_range, leave_out, vacuum_only=False, near=2.5):
    """Graphs with targets, sorted into train, valid, test (unseen clusters) and unseen (molecules)."""
    parts = {"train": [], "valid": [], "test": [], "unseen": []}
    for path in sorted(Path(folder).glob("*.xyz")):
        name, in_field = path.stem.removesuffix("_field"), path.stem.endswith("_field")
        if in_field and (vacuum_only or long_range is None):
            continue  # without explicit terms nothing can represent the external charges
        charges = np.load(path.with_suffix(".npz")) if in_field else None
        for k, atoms in enumerate(read(path, ":")):
            field = charges[atoms.info["config"]] if in_field else None
            energy = atoms.info["REF_energy"] - sum(atomic[z] for z in atoms.numbers)
            forces = atoms.arrays["REF_forces"]
            if long_range is not None:
                e, f = explicit(long_range, atoms, field)
                energy, forces = energy - e, forces - f
            molecule = atoms.arrays["molecule"].astype(int)
            exposed = np.zeros(molecule.max() + 1, dtype=bool)
            if in_field:
                close = np.linalg.norm(atoms.positions[:, None] - field[None, :, 1:], axis=-1).min(1) < near
                np.logical_or.at(exposed, molecule, close)
            g = graph(atoms, model)
            g.target_forces = torch.as_tensor(forces, dtype=torch.float32)
            g.force_weight = torch.as_tensor(~exposed[molecule], dtype=torch.float32)
            g.energy_weight = torch.tensor([float(not exposed.any())]).double()
            g.target_energy = torch.tensor([energy], dtype=torch.float64)
            g.composition = torch.tensor([[float((atoms.numbers == z).sum()) for z in ELEMENTS]]).double()
            g.atoms_in_system = torch.tensor([len(atoms)])
            g.molecule_of_atom = torch.as_tensor(molecule)
            g.molecules_in_system = torch.tensor([len(exposed)])
            info = {"name": name, "field": in_field, "exposed": exposed}
            part = "valid" if k % 10 == 4 else "test" if k % 10 == 9 else "train"
            parts["unseen" if name in leave_out else part].append((g, info))
    return parts


def batches(graphs, size, shuffle, device):
    from mace.tools import torch_geometric

    loader = torch_geometric.dataloader.DataLoader(graphs, batch_size=size, shuffle=shuffle, drop_last=False)
    for batch in loader:
        yield batch.to(device)


def run(model, batch, training):
    out = model(batch.to_dict(), training=training, compute_force=True)
    first = torch.cumsum(batch.molecules_in_system, 0) - batch.molecules_in_system
    molecule = batch.molecule_of_atom + first[batch.batch]
    d_force = out["forces"] - batch.target_forces
    net = d_force.new_zeros(int(batch.molecules_in_system.sum()), 3).index_add(0, molecule, d_force)
    counted = net.new_zeros(len(net)).index_reduce(0, molecule, batch.force_weight, "amax")
    return out["energy"].double() - batch.target_energy, d_force, net, counted


def weighted_mean(squares, weight):
    """Mean over the rows that count; 0 if there are none."""
    return (squares.mean(1) * weight).sum() / weight.sum().clamp(min=1)


def score(model, data, offsets, size, device):
    """Errors of one set, in total and by molecule; energies are per atom after the offsets per element.

    Molecules next to an external charge, and energies of clusters with such molecules, are not counted. The
    force error of those molecules is given separately.
    """
    rows = []
    for k in range(0, len(data), size):
        graphs, infos = zip(*data[k : k + size], strict=True)
        batch = next(batches(list(graphs), size, False, device))
        with torch.enable_grad():
            energy, force, net, _ = (t.detach() for t in run(model, batch, False))
        energy = energy - batch.composition @ offsets
        split_force = force.split(batch.atoms_in_system.tolist())
        split_net = net.split(batch.molecules_in_system.tolist())
        for g, info, e, n, f, m in zip(
            graphs, infos, energy, batch.atoms_in_system, split_force, split_net, strict=True
        ):
            exposed = torch.as_tensor(info["exposed"], device=device)
            inner = g.force_weight.to(device) > 0
            rows.append(
                {
                    "group": info["name"] + (" (field)" if info["field"] else ""),
                    "energy": np.nan if exposed.any() else float(e / n) ** 2,
                    "force": f[inner].square().mean().item(),
                    "net": m[~exposed].square().mean().item(),
                    "net_exposed": m[exposed].square().mean().item(),
                }
            )

    def summary(rows):
        rms = {}
        for key in ("energy", "force", "net", "net_exposed"):
            values = [r[key] for r in rows if np.isfinite(r[key])]
            rms[key] = 1000 * float(np.sqrt(np.mean(values))) if values else 0.0
        return {
            "n": len(rows),
            "energy_mev_atom": round(rms["energy"], 3),
            "force_mev_a": round(rms["force"], 2),
            "molecule_force_mev_a": round(rms["net"], 2),
            "same_next_to_external_charges": round(rms["net_exposed"], 2),
        }

    groups = sorted({r["group"] for r in rows})
    return {"all": summary(rows)} | {g: summary([r for r in rows if r["group"] == g]) for g in groups}


def loss_of(result):
    """The training loss, from the errors of ``score``."""
    e, f, m = (result["all"][k] / 1000 for k in ("energy_mev_atom", "force_mev_a", "molecule_force_mev_a"))
    return 10 * f**2 + 1000 * e**2 + 100 * m**2


def fit_offsets(model, data, size, device):
    """Constants per element (eV) that remove the difference between the QM levels, by least squares."""
    composition, energy = [], []
    for batch in batches([g for g, _ in data], size, False, device):
        with torch.no_grad():
            out = model(batch.to_dict(), training=False, compute_force=False)
        use = batch.energy_weight > 0
        energy.append((out["energy"].double() - batch.target_energy)[use])
        composition.append(batch.composition[use])
    a, y = torch.cat(composition), torch.cat(energy)
    weight = 1 / a.sum(1)
    gram = (a * weight[:, None]).T @ (a * weight[:, None])
    ridge = 1e-6 * gram.diagonal().mean() * torch.eye(len(ELEMENTS), device=a.device, dtype=a.dtype)
    return torch.linalg.solve(gram + ridge, (a * weight[:, None]).T @ (y * weight))


def prepare_ccsd_t(path, folder, count, model, long_range, device):
    """Training and validation dimers as (triplet of systems, energy left for the network, weight)."""
    held_out = []
    for file in Path(folder).glob("*.xyz"):
        first = read(file, 0)
        one = first[first.arrays["molecule"] == 0]
        held_out.append(molecule_key(one.numbers, find_bonds(one.numbers, one.positions)))
    data, lists = load_dimers(path, held_out, count)
    out = []
    for index in lists:
        items = [dimer(data, d) for d in index]
        rest = data["ccsd_t"][index] - explicit_energies(long_range, items, device).sum(1)
        # Errors count relative to the energy above 3 kcal/mol, absolutely below.
        weight = 1 / (1 + np.abs(data["ccsd_t"][index]) / (3 * KCAL))
        out.append(list(zip([triplet(i, model) for i in items], rest, weight, strict=True)))
    return out


def dimer_batches(items, size, device):
    """Batches of triplets with their targets and weights."""
    for k in range(0, len(items), size):
        systems, rest, weight = zip(*items[k : k + size], strict=True)
        batch = next(batches([s for t in systems for s in t], 3 * size, False, device))
        yield batch, torch.tensor(rest, device=device), torch.tensor(weight, device=device)


def ccsd_t_error(model, items, device, size=32):
    """Mean squared weighted error (eV^2) of the interaction energies."""
    total = 0.0
    for batch, rest, weight in dimer_batches(items, size, device):
        with torch.no_grad():
            total += (weight * (interaction_energy(model, batch) - rest)).square().sum().item()
    return total / len(items)


def dimer_energies(model, long_range, folder, device):
    """Interaction energies of our SAPT(DFT) dimers: ratio to the reference and error, by molecule."""
    result = {}
    for path in sorted(Path(folder).glob("*.xyz")):
        rows = {"far": [], "close": []}
        for atoms in read(path, ":"):
            first = atoms.arrays["molecule"] == 0
            systems = [graph(a, model) for a in (atoms, atoms[first], atoms[~first])]
            batch = next(batches(systems, 3, False, device))
            with torch.no_grad():
                e = model(batch.to_dict(), training=False, compute_force=False)["energy"].double()
            energy = float(e[0] - e[1] - e[2])
            if long_range is not None:
                energy += explicit(long_range, atoms)[0]
            rows[atoms.info["set"]].append((energy / KCAL, atoms.info["sapt_total"] / KCAL))
        result[path.stem] = {}
        for kind, values in rows.items():
            m, r = np.array(values).T
            result[path.stem][kind] = {
                "model_sum": round(float(m.sum()), 3),
                "sapt_sum": round(float(r.sum()), 3),
                "ratio": round(float(m.sum() / r.sum()), 3),
                "rms_error_kcal": round(float(np.sqrt(((m - r) ** 2).mean())), 3),
            }
    return result


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("out", type=Path, help="folder for the model and the results")
    parser.add_argument("--base", required=True, help="public MACELES-OFF model file")
    parser.add_argument("--induction", help="induction.pt of the fitted charges")
    parser.add_argument("--volumes", help="volumes_sapt_dft.pt of the fitted dispersion")
    parser.add_argument("--no-long-range", action="store_true")
    parser.add_argument("--vacuum-only", action="store_true", help="skip clusters in external charges")
    parser.add_argument("--clusters", default="data/clusters")
    parser.add_argument("--dimers", default="data/sapt")
    parser.add_argument("--ccsd-t", help="DES370K dimers from scripts/import_des370k.py")
    parser.add_argument("--ccsd-t-count", type=int, default=12000, help="number of training dimers")
    parser.add_argument("--ccsd-t-weight", type=float, default=1000.0, help="per eV^2")
    parser.add_argument("--leave-out", nargs="*", default=[], help="molecules not trained on")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--minutes", type=float, default=90, help="stop after this time")
    parser.add_argument("--rate", type=float, default=1e-3)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.no_long_range == bool(args.induction and args.volumes):
        parser.error("give both --induction and --volumes, or --no-long-range")
    warnings.filterwarnings("ignore")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.5)  # the card is shared with other programs

    model, atomic = load_base(args.base, device)
    long_range = None if args.no_long_range else load_long_range(args.induction, args.volumes, device)
    data = load_clusters(args.clusters, model, atomic, long_range, args.leave_out, args.vacuum_only)
    print({k: len(v) for k, v in data.items()}, flush=True)
    exposed = np.concatenate([info["exposed"] for _, info in data["train"]])
    print(f"molecules next to external charges, not used: {exposed.sum()} of {len(exposed)}", flush=True)
    offsets = fit_offsets(model, data["train"], args.batch, device)
    learned, checked = [], []
    if args.ccsd_t:
        learned, checked = prepare_ccsd_t(
            args.ccsd_t, args.dimers, args.ccsd_t_count, model, long_range, device
        )
        print(f"CCSD(T) dimers: {len(learned)} training, {len(checked)} validation", flush=True)
    result = {"args": vars(args) | {"out": str(args.out)}, "before": {}, "after": {}}
    for part in ("valid", "test", "unseen"):
        if data[part]:
            result["before"][part] = score(model, data[part], offsets, args.batch, device)
            print("before", part, result["before"][part]["all"], flush=True)

    parameters = [p for p in model.parameters() if p.is_floating_point()]
    for p in parameters:
        p.requires_grad_(True)
    # Loaded again and not copied: the converted model does not survive a deepcopy.
    average = load_base(args.base, device)[0].requires_grad_(False)
    optimizer = torch.optim.Adam(parameters, lr=args.rate, amsgrad=True)
    total = args.epochs * -(-len(data["train"]) // args.batch)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda k: 0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * min(k / total, 1)))
    )
    best = (np.inf, 0, copy.deepcopy(average.state_dict()), offsets)
    begin, step = time.time(), 0
    for epoch in range(1, args.epochs + 1):
        if epoch % 10 == 1:
            # A new total size costs 0.3 s of set-up, so batches keep their members for ten epochs.
            groups = list(batches([g for g, _ in data["train"]], args.batch, True, "cpu"))
            pairs = []
            if learned:
                size = min(max(1, args.ccsd_t_count * 10 // (args.epochs * len(groups))), 24)
                chosen = np.random.default_rng(args.seed + epoch).permutation(len(learned))
                chosen = np.resize(chosen, size * len(groups))
                pairs = list(dimer_batches([learned[k] for k in chosen], size, "cpu"))
        for k in torch.randperm(len(groups)).tolist():
            batch = groups[k].clone().to(device)
            energy, force, net, counted = run(model, batch, True)
            energy = (energy - batch.composition @ offsets) / batch.atoms_in_system
            loss = 10 * weighted_mean(force.square(), batch.force_weight)
            loss = loss + 100 * weighted_mean(net.square(), counted)
            loss = loss + 1000 * weighted_mean(energy.square()[:, None], batch.energy_weight).float()
            if pairs:
                systems, rest, weight = (t.to(device) for t in (pairs[k][0].clone(), *pairs[k][1:]))
                miss = weight * (interaction_energy(model, systems, training=True) - rest)
                loss = loss + args.ccsd_t_weight * miss.square().mean().float()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 10.0)
            optimizer.step()
            schedule.step()
            step += 1
            keep = min(0.99, (1 + step) / (10 + step))
            with torch.no_grad():
                for slow, now in zip(average.parameters(), model.parameters(), strict=True):
                    slow.lerp_(now, 1 - keep)
        offsets = fit_offsets(average, data["train"], args.batch, device)
        errors = score(average, data["valid"], offsets, args.batch, device)
        value = loss_of(errors)
        if checked:
            pair_error = ccsd_t_error(average, checked, device)
            value += args.ccsd_t_weight * pair_error
            errors["all"]["ccsd_t_rms_weighted_kcal"] = round(pair_error**0.5 / KCAL, 3)
        if not np.isfinite(value):
            raise RuntimeError("the training diverged")
        if value < best[0]:
            best = (value, epoch, copy.deepcopy(average.state_dict()), offsets)
        minutes = (time.time() - begin) / 60
        if epoch <= 3 or epoch % 5 == 0:
            print(f"epoch {epoch} {minutes:.1f} min valid {value:.5f} {errors['all']}", flush=True)
        if minutes > args.minutes:
            print("time limit reached")
            break
    average.load_state_dict(best[2])
    saved = {"state": best[2], "offsets": dict(zip(ELEMENTS, best[3].tolist(), strict=True)), "atomic": atomic}
    saved |= {"induction": args.induction, "volumes": args.volumes}
    torch.save(saved, args.out / "short_range.pt")
    result["best_epoch"], result["minutes"] = best[1], round((time.time() - begin) / 60, 1)
    for part in ("valid", "test", "unseen"):
        if data[part]:
            result["after"][part] = score(average, data[part], best[3], args.batch, device)
            print("after", part, json.dumps(result["after"][part], indent=1), flush=True)
    result["dimers"] = dimer_energies(average, long_range, args.dimers, device)
    (args.out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result["dimers"], indent=1))
    print(f"largest GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
