#!/usr/bin/env python3
"""Fit the short-range network to SPICE 2, our vacuum clusters and CCSD(T) dimers together (docs/DESIGN.md, step 5).

Every training step holds one liquid cluster, a few CCSD(T) dimers, and as many SPICE systems as fit, so the small sets
are not drowned by the large one. The explicit terms are subtracted from all targets beforehand. SPICE and the
clusters come from different QM levels, which also differ in the forces inside molecules. The clusters therefore have
their own output layers (head) and energy offsets; all other layers are shared. The main head, trained on SPICE and
CCSD(T), is the one for simulations. --one-head trains without this separation, and --no-clusters leaves our clusters out, to test their QM level. Clusters computed inside external point charges are never used.

--trimers adds three-molecule energies and forces (physmlff.trimers): one trimer per step, seven systems. Cluster
energies alone do not tell the network which part of an error belongs to pairs and which to groups of three.

--pairs adds CCSD(T) energies and forces of pairs (REF_pair_energy, REF_pair_forces), a few pairs per step.

Molecules named with --leave-out are in no training set; 5 % of the SPICE molecules are kept for validation.
--check only gives the errors of existing models on those SPICE molecules.
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import h5py
import numpy as np
import torch
from ase.io import read
from train_short_range import (
    dimer_energies,
    load_clusters,
    prepare_ccsd_t,
    prepare_own_pairs,
    score,
    weighted_mean,
)

from physmlff.conformations import Conformations, molecule_key, split_by_key
from physmlff.longrange import load_long_range
from physmlff.shortrange import add_cluster_head, load_base, load_fine_tuned
from physmlff.systems import Systems, evaluate, fill, from_list, make_batch
from physmlff.topology import find_bonds
from physmlff.trimers import Trimers, load_trimers, trimer_errors
from physmlff.units import KCAL, KJ

ELEMENTS = [1, 6, 7, 8]


def molecule_keys(folder):
    """Key of every one of our molecules, by name."""
    keys = {}
    for file in sorted(Path(folder).glob("*.xyz")):
        first = read(file, 0)
        one = first[first.arrays["molecule"] == 0]
        keys[file.stem] = molecule_key(one.numbers, find_bonds(one.numbers, one.positions))
    return keys


def load_spice(path, rest_path, left_out, induction, volumes, largest_force, device):
    """All systems, the training indices, and validation indices by kind of system."""
    with h5py.File(rest_path) as f:
        if (f.attrs["induction"], f.attrs["volumes"]) != (induction, volumes):
            raise ValueError(f"{rest_path} was made with other explicit terms")
        energy, forces, edges = f["energy"][()], f["forces"][()], f["edges"][()]
    with h5py.File(path) as f:
        fields = (
            "numbers",
            "atom_start",
            "bonds",
            "bond_start",
            "entry",
            "position_start",
            "positions",
            "molecule",
        )
        raw = {k: f[k][()] for k in fields}
        strongest = np.maximum.reduceat(np.linalg.norm(f["forces"][()], axis=1), raw["position_start"][:-1])
        keys = [k.split(",") for k in f["keys"].asstr()[()]]
        subset = f["subset"].asstr()[()]
    names, inverse = np.unique(np.concatenate(keys), return_inverse=True)
    split = split_by_key(names, test=0.0, validation=0.05, held_out=left_out)[inverse]
    count = np.array([len(k) for k in keys])
    part = np.maximum.reduceat(split, np.cumsum(count) - count)
    kind = np.where(count == 1, "single molecules", np.where(count == 2, "dimers", "in water"))
    kind = np.where(np.char.find(subset.astype(str), "Amino Acid Ligand") >= 0, "amino acid + ligand", kind)
    entry, good = raw["entry"], strongest < largest_force
    data = Systems(Conformations(*(raw[k] for k in fields), device=device), energy, forces, edges)
    train = np.nonzero((part[entry] == 0) & good)[0]
    random, checks = np.random.default_rng(0), {}
    first = np.searchsorted(entry, np.arange(len(keys)))
    for name in np.unique(kind):
        # Up to ten conformations each of randomly chosen entries.
        chosen = random.permutation(np.nonzero((part == 1) & (kind == name))[0])[:80]
        if len(chosen):
            picks = [first[k] + random.permutation((entry == k).sum())[:10] for k in chosen]
            index = np.sort(np.concatenate(picks))
            checks[name] = index[good[index]]
    print(f"SPICE: {len(train)} training conformations, {(part == 0).sum()} of {len(keys)} entries;", end=" ")
    print(f"{(part == 1).sum()} entries validation, {(part == 2).sum()} left out;", end=" ")
    print(f"{(~good).sum()} conformations with a force above {largest_force} eV/A dropped", flush=True)
    return data, train, checks, {"keys": keys, "kind": kind, "good": good}


def composition(batch):
    """Atoms of every element in every system."""
    one_hot = (batch.numbers[:, None] == torch.tensor(ELEMENTS, device=batch.numbers.device)).double()
    return one_hot.new_zeros(len(batch.size), len(ELEMENTS)).index_add(0, batch.owner, one_hot)


class Trainer:
    """Sizes and lookups that every batch needs."""

    def __init__(self, model, n_atoms, n_edges, device):
        self.n_atoms, self.n_edges, self.device = n_atoms, n_edges, device
        self.cutoff = float(model.r_max)
        self.element_index = torch.full((119,), -1, device=device)
        self.element_index[model.atomic_numbers.long()] = torch.arange(
            len(model.atomic_numbers), device=device
        )

    def batch(self, parts):
        return make_batch(parts, self.element_index, self.cutoff, self.n_atoms, self.n_edges)

    def through(self, data, index):
        """The systems in batches that are as full as possible."""
        start = 0
        while start < len(index):
            end = fill(index, data.atoms, data.edges, self.n_atoms - 2, self.n_edges, start)
            if end == start:
                raise ValueError("a system is larger than a batch")
            yield index[start:end], self.batch([(data, index[start:end])])
            start = end

    def predict(self, model, data, index):
        """Energy differences, compositions, and mean squared force errors (atoms, molecules) of every system."""
        out = []
        for _, b in self.through(data, index):
            energy, force = evaluate(model, b)
            d = force.detach() - b.forces
            net = d.new_zeros(len(b.several), 3).index_add(0, b.molecule, d)
            use = b.force_counts > 0
            count = d.new_zeros(len(b.size)).index_add(0, b.owner, use.float())
            atom = d.new_zeros(len(b.size)).index_add(0, b.owner, d.square().mean(1) * use)
            system = torch.zeros(len(b.several), device=d.device, dtype=torch.long)
            system[b.molecule] = b.owner
            fine = torch.zeros(len(b.several), device=d.device).index_reduce(
                0, b.molecule, b.force_counts, "amax"
            )
            fine = fine * b.several
            molecules = d.new_zeros(len(b.size)).index_add(0, system, fine)
            whole = d.new_zeros(len(b.size)).index_add(0, system, net.square().mean(1) * fine)
            out.append(
                [
                    energy.detach() - b.energy,
                    composition(b),
                    atom / count,
                    whole / molecules,
                    b.energy_counts,
                    b.size,
                ]
            )
        return [torch.cat(v) for v in zip(*out, strict=True)]


def fit_offset(d_energy, comp, counts):
    """Constant per element (eV) that removes the mean energy difference, by least squares."""
    use = counts > 0
    a, y = comp[use], d_energy[use]
    weight = 1 / a.sum(1)
    gram = (a * weight[:, None]).T @ (a * weight[:, None])
    ridge = 1e-6 * gram.diagonal().mean() * torch.eye(len(ELEMENTS), device=a.device, dtype=a.dtype)
    return torch.linalg.solve(gram + ridge, (a * weight[:, None]).T @ (y * weight))


def summary(predicted, offset, entry=None):
    """Root-mean-square errors. ``conformer``: energies relative to the mean of the same molecule or dimer."""
    d_energy, comp, atom, whole, counts, size = predicted
    e = d_energy - comp @ offset
    use = counts > 0

    def rms(values, scale):
        values = values[torch.isfinite(values)]
        return round(scale * float(values.mean().sqrt()), 3) if len(values) else None

    result = {
        "n": len(e),
        "energy_mev_atom": rms((e / size)[use].square(), 1000),
        "force_mev_a": rms(atom, 1000),
        "molecule_force_mev_a": rms(whole, 1000),
    }
    if entry is not None:
        _, group = np.unique(entry, return_inverse=True)
        group = torch.as_tensor(group, device=e.device)
        mean = e.new_zeros(int(group.max()) + 1).index_reduce(0, group, e, "mean", include_self=False)
        result["conformer_kj_mol"] = rms((e - mean[group]).square(), 1 / KJ)
    return result


def check_spice(trainer, model, spice, checks, offset):
    entry = spice.conformations.entry.cpu().numpy()
    return {k: summary(trainer.predict(model, spice, v), offset, entry[v]) for k, v in checks.items()}


def loss_terms(batch, energy, force, source, offset):
    """The loss of one set, as in docs/DESIGN.md."""
    mine = batch.source == source
    d = force - batch.forces
    e = (energy - batch.energy - composition(batch) @ offset) / batch.size
    loss = 1000 * weighted_mean(e[mine].square()[:, None], batch.energy_counts[mine]).float()
    atoms = mine[batch.owner]
    loss = loss + 10 * weighted_mean(d.square(), batch.force_counts * atoms)
    net = d.new_zeros(len(batch.several), 3).index_add(0, batch.molecule, d)
    counted = d.new_zeros(len(net)).index_reduce(0, batch.molecule, batch.force_counts * atoms, "amax")
    return loss + 100 * weighted_mean(net.square(), counted * batch.several)


def cluster_systems(rows, cutoff, device):
    """The clusters of ``load_clusters`` in the form used here."""
    items = []
    for g, _ in rows:
        values = (g.atomic_numbers, g.positions, g.molecule_of_atom, g.target_energy, g.target_forces)
        z, x, m, e, f = (v.cpu().numpy() for v in values)
        items.append((z, x, m, float(e[0]), f, 1.0, np.ones(len(z))))
    return from_list(items, cutoff, device)


def dimer_systems(rows, cutoff, device):
    """Three systems per CCSD(T) dimer (both, first, second), and the energies and weights of the dimers."""
    items = []
    for systems, _, _ in rows:
        for g in systems:
            z, x = g.atomic_numbers.cpu().numpy(), g.positions.cpu().numpy()
            items.append((z, x, np.zeros(len(z)), 0.0, np.zeros_like(x), 0.0, np.zeros(len(z))))
    rest, weight = (torch.tensor([float(r[k]) for r in rows], device=device).double() for k in (1, 2))
    return from_list(items, cutoff, device), rest, weight


def interaction(energy):
    e = energy.reshape(-1, 3)
    return e[:, 0] - e[:, 1] - e[:, 2]


def ccsd_t_error(trainer, model, data, rest, weight, size=16):
    """Mean squared weighted error (eV^2) of the interaction energies."""
    total = 0.0
    for k in range(0, len(rest), size):
        index = np.arange(3 * k, min(3 * (k + size), len(data)))
        energy, _ = evaluate(model, trainer.batch([(data, index)]), forces=False)
        miss = weight[k : k + size] * (interaction(energy) - rest[k : k + size])
        total += miss.square().sum().item()
    return total / len(rest)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("out", type=Path, help="folder for the model and the results")
    parser.add_argument("--base", required=True, help="public MACELES-OFF model file")
    parser.add_argument("--start", help="short_range.pt of an earlier training to continue from")
    parser.add_argument("--induction", required=True, help="induction.pt of the fitted charges")
    parser.add_argument("--volumes", required=True, help="volumes_sapt_dft.pt of the fitted dispersion")
    parser.add_argument("--spice", default="data/spice_chno.h5")
    parser.add_argument("--spice-rest", default="data/spice_rest.h5", help="from scripts/prepare_spice.py")
    parser.add_argument("--clusters", default="data/clusters")
    parser.add_argument("--dimers", default="data/sapt")
    parser.add_argument("--ccsd-t", default="data/des370k_chno.npz")
    parser.add_argument("--ccsd-t-count", type=int, default=12000, help="number of training dimers")
    parser.add_argument("--ccsd-t-weight", type=float, default=1000.0, help="per eV^2")
    parser.add_argument(
        "--own-pairs", type=int, default=0, help="CCSD(T) scans of our own molecules, this many pairs per step"
    )
    parser.add_argument("--own-pairs-of", nargs="+", help="only these molecules (default: all but --leave-out)")
    parser.add_argument("--trimers", help="folder with three-molecule energies and forces")
    parser.add_argument(
        "--trimer-weights",
        type=float,
        nargs=3,
        default=[1e4, 1e3, 1e4],
        metavar=("E", "F", "M"),
        help="energy (per eV^2), atomic forces and forces on whole molecules (per eV^2/A^2)",
    )
    parser.add_argument("--pairs", help="folder with CCSD(T) energies and forces of pairs")
    parser.add_argument("--pairs-per-step", type=int, default=2)
    parser.add_argument(
        "--pair-weights", type=float, nargs=3, default=[1e3, 1e3, 1e4], metavar=("E", "F", "M"), help="as above"
    )
    parser.add_argument("--no-clusters", action="store_true", help="do not train on our clusters")
    parser.add_argument("--one-head", action="store_true", help="the same output layers for all sets")
    parser.add_argument("--leave-out", nargs="*", default=[], help="molecules not trained on")
    parser.add_argument("--passes", type=float, default=2.0, help="passes through SPICE")
    parser.add_argument("--steps", type=int, help="stop after this many steps instead")
    parser.add_argument("--rate", type=float, default=1e-3)
    parser.add_argument("--atoms", type=int, default=1300, help="atoms per step")
    parser.add_argument("--edges", type=int, default=28000, help="ordered atom pairs per step")
    parser.add_argument("--dimers-per-step", type=int, default=8)
    parser.add_argument("--largest-force", type=float, default=10.0, help="eV/A, above it SPICE is not used")
    parser.add_argument("--evaluate-every", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--check", nargs="*", help="only check these models on SPICE")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.5)  # the card is shared with other programs

    model, atomic = load_base(args.base, device)
    trainer = Trainer(model, args.atoms, args.edges, device)
    names = molecule_keys(args.dimers)
    spice, order, checks, info = load_spice(
        args.spice,
        args.spice_rest,
        [names[n] for n in args.leave_out],
        args.induction,
        args.volumes,
        args.largest_force,
        device,
    )
    kinds = spice.conformations.numbers.cpu().numpy()
    counts = np.add.reduceat(np.eye(119)[kinds], spice.conformations.atom_start.cpu().numpy()[:-1])
    entry = spice.conformations.entry.cpu().numpy()
    isolated = np.array([sum(n * atomic[z] for z, n in enumerate(c) if n) for c in counts])
    spice.energy -= torch.as_tensor(isolated[entry], device=device)
    random = np.random.default_rng(args.seed)
    sample = np.sort(random.permutation(order)[:3000])

    def spice_offset(m):
        p = trainer.predict(m, spice, sample)
        return fit_offset(p[0], p[1], p[4])

    if args.check is not None:
        ours = set(names.values())
        single = [k for k, v in enumerate(info["keys"]) if len(v) == 1 and v[0] in ours]
        index = np.nonzero(np.isin(entry, single) & info["good"])[0]
        if len(index):
            checks["our molecules, single"] = np.sort(random.permutation(index)[:1500])
        pairs = [k for k, v in enumerate(info["keys"]) if len(v) == 2 and set(v) <= ours]
        index = np.nonzero(np.isin(entry, pairs) & info["good"])[0]
        if len(index):
            checks["our molecules, dimers"] = np.sort(random.permutation(index)[:1500])
        result = {}
        for path in args.check:
            network = model if path == "base" else load_fine_tuned(path, args.base, device)[0]
            result[path] = check_spice(trainer, network, spice, checks, spice_offset(network))
            print(path, json.dumps(result[path], indent=1), flush=True)
        (args.out / "spice_check.json").write_text(json.dumps(result, indent=1))
        return

    long_range = load_long_range(args.induction, args.volumes, device)
    graphs = load_clusters(args.clusters, model, atomic, long_range, args.leave_out)
    clusters = {k: cluster_systems(v, trainer.cutoff, device) for k, v in graphs.items() if v}
    two_heads = not (args.one_head or args.no_clusters)
    if two_heads:
        add_cluster_head(model, args.base, device)
        for data in clusters.values():
            data.cluster_head = True
    learned, checked = prepare_ccsd_t(args.ccsd_t, args.dimers, args.ccsd_t_count, model, long_range, device)
    others = len(learned)
    if args.own_pairs:
        chosen = set(args.own_pairs_of or names) - set(args.leave_out)
        keys = {names[n] for n in chosen}
        learned = learned + prepare_own_pairs(args.ccsd_t, keys, model, long_range, device)
    dimers = dimer_systems(learned, trainer.cutoff, device)
    checked = dimer_systems(checked, trainer.cutoff, device)
    print({k: len(v) for k, v in clusters.items()}, "clusters;", others, "CCSD(T) dimers;", end=" ")
    print(len(learned) - others, "scans of our own molecules", flush=True)

    trimers = trimers_checked = None
    if args.trimers:
        rows = load_trimers(args.trimers, args.leave_out)
        trimers, trimers_checked = (Trimers(v, long_range, trainer.cutoff, device) for v in rows)
        print(len(trimers), "training and", len(trimers_checked), "validation trimers;", end=" ")
        print("start:", json.dumps(trimer_errors(trainer, model, trimers_checked)), flush=True)

    pairs = pairs_checked = None
    if args.pairs:
        rows = load_trimers(args.pairs, args.leave_out, together=True)
        pairs, pairs_checked = (Trimers(v, long_range, trainer.cutoff, device, count=2) for v in rows)
        print(len(pairs), "training and", len(pairs_checked), "validation pairs with forces;", end=" ")
        print("start:", json.dumps(trimer_errors(trainer, model, pairs_checked)), flush=True)

    def cluster_offset(m):
        p = trainer.predict(m, clusters["train"], np.arange(len(clusters["train"])))
        return fit_offset(p[0], p[1], p[4])

    parameters = [p for p in model.parameters() if p.is_floating_point()]
    for p in parameters:
        p.requires_grad_(True)
    average = load_base(args.base, device)[0]  # a copy; deepcopy does not work here
    if two_heads:
        add_cluster_head(average, args.base, device)
    if args.start:
        state = torch.load(args.start, map_location=device, weights_only=True)["state"]
        model.load_state_dict(state)
        average.load_state_dict(state)
    average.requires_grad_(False)
    offsets = [spice_offset(average), cluster_offset(average)]
    optimizer = torch.optim.Adam(parameters, lr=args.rate, amsgrad=True)

    # Steps are planned from the space that the small sets leave for SPICE.
    def small_parts(step):
        parts = []
        if not args.no_clusters:
            n = len(clusters["train"])
            if step % n == 0:
                small_parts.clusters = random.permutation(n)
            parts.append((clusters["train"], small_parts.clusters[[step % n]]))
        if trimers is not None:
            if step % len(trimers) == 0:
                small_parts.trimers = random.permutation(len(trimers))
            small_parts.trimer = small_parts.trimers[[step % len(trimers)]]
            parts.append((trimers.systems, trimers.index(small_parts.trimer)))
        if pairs is not None:
            small_parts.pair = random.permutation(len(pairs))[: args.pairs_per_step]
            parts.append((pairs.systems, pairs.index(small_parts.pair)))
        pick = random.integers(0, others, args.dimers_per_step)
        if args.own_pairs:
            pick = np.r_[pick, random.integers(others, len(learned), args.own_pairs)]
        parts.append((dimers[0], (3 * pick[:, None] + np.arange(3)).ravel()))
        return parts, pick

    small = [small_parts(k)[0] for k in range(600)]
    space = args.atoms - 2 - np.mean([sum(d.atoms[i].sum() for d, i in p) for p in small])
    space_edges = args.edges - np.mean([sum(d.edges[i].sum() for d, i in p) for p in small])
    load = max(spice.atoms[order].sum() / space, spice.edges[order].sum() / space_edges)
    total = args.steps or int(1.03 * args.passes * load)
    print(f"{total} steps planned, {space:.0f} SPICE atoms per step", flush=True)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda k: 0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * min(k / total, 1)))
    )
    queue, start, seen, best, history = random.permutation(order), 0, 0, np.inf, []
    begin = time.time()

    def save(values, name="short_range.pt"):
        final = offsets[0] if args.no_clusters or two_heads else offsets[1]
        saved = {"state": average.state_dict(), "atomic": atomic}
        saved |= {"offsets": dict(zip(ELEMENTS, final.tolist(), strict=True))}
        saved |= {"induction": args.induction, "volumes": args.volumes, "step": values["step"]}
        torch.save(saved, args.out / name)

    def group_loss(data, chosen, weights):
        """Loss of the trimers or pairs in the current step."""
        mine = batch.source == 1 + next(k for k, (d, _) in enumerate(parts) if d is data.systems)
        errors = data.errors(chosen, energy[mine], force[mine[batch.owner]])
        return sum(w * e.square().mean().float() for w, e in zip(weights, errors, strict=True))

    for step in range(1, total + 1):
        parts, pick = small_parts(step - 1)
        left_atoms = args.atoms - 2 - sum(d.atoms[i].sum() for d, i in parts)
        left_edges = args.edges - sum(d.edges[i].sum() for d, i in parts)
        end = fill(queue, spice.atoms, spice.edges, left_atoms, left_edges, start)
        if end == start:
            raise ValueError("no space for SPICE; raise --atoms or --edges")
        batch = trainer.batch([(spice, queue[start:end]), *parts])
        seen, start = seen + end - start, end
        if start > len(queue) - args.atoms:
            queue, start = np.r_[queue[start:], random.permutation(order)], 0
        energy, force = evaluate(model, batch, training=True)
        loss = loss_terms(batch, energy, force, 0, offsets[0])
        if not args.no_clusters:
            loss = loss + loss_terms(batch, energy, force, 1, offsets[1])
        pick = torch.as_tensor(pick, device=device)
        miss = dimers[2][pick] * (interaction(energy[-3 * len(pick) :]) - dimers[1][pick])
        loss = loss + args.ccsd_t_weight * miss.square().mean().float()
        if trimers is not None:
            loss = loss + group_loss(trimers, small_parts.trimer, args.trimer_weights)
        if pairs is not None:
            loss = loss + group_loss(pairs, small_parts.pair, args.pair_weights)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 10.0)
        optimizer.step()
        schedule.step()
        keep = min(0.999, (1 + step) / (10 + step))
        with torch.no_grad():
            for slow, now in zip(average.parameters(), model.parameters(), strict=True):
                slow.lerp_(now, 1 - keep)
        if step % args.evaluate_every and step not in (200, total):
            continue
        offsets = [spice_offset(average), cluster_offset(average)]
        values = {"step": step, "minutes": round((time.time() - begin) / 60, 1)}
        values["passes"] = round(seen / len(order), 3)
        values["spice"] = check_spice(trainer, average, spice, checks, offsets[0])
        valid = clusters["valid"]
        p = trainer.predict(average, valid, np.arange(len(valid)))
        values["clusters"] = summary(p, offsets[1])
        if two_heads:
            valid.cluster_head = False
            p = trainer.predict(average, valid, np.arange(len(valid)))
            valid.cluster_head = True
            values["clusters, main head"] = summary(p, fit_offset(p[0], p[1], p[4]))
        pair_error = ccsd_t_error(trainer, average, *checked)
        values["ccsd_t_rms_weighted_kcal"] = round(pair_error**0.5 / KCAL, 3)

        def loss_of(r):
            e, f, m = (r[k] or 0 for k in ("energy_mev_atom", "force_mev_a", "molecule_force_mev_a"))
            return 1e-6 * (1000 * e**2 + 10 * f**2 + 100 * m**2)

        value = (
            float(np.mean([loss_of(r) for r in values["spice"].values()])) + args.ccsd_t_weight * pair_error
        )
        value += 0 if args.no_clusters else loss_of(values["clusters"])
        for label, data, weights in (
            ("trimers_kcal", trimers_checked, args.trimer_weights),
            ("pairs_kcal", pairs_checked, args.pair_weights),
        ):
            if data is not None:
                values[label] = trimer_errors(trainer, average, data)
                keys = ("energy", "force", "molecule_force")
                value += sum(
                    w * (values[label][k] * KCAL) ** 2 for w, k in zip(weights, keys, strict=True)
                )
        if not np.isfinite(value):
            raise RuntimeError("the training diverged")
        values["valid"] = round(value, 5)
        history.append(values)
        print(json.dumps(values), flush=True)
        if value < best:
            best = value
            save(values, "best.pt")
        save(values)  # the last network is the one used: a few trimers can decide which value is the best
    result = {"args": vars(args) | {"out": str(args.out)}, "history": history, "after": {}}
    average.load_state_dict(
        torch.load(args.out / "short_range.pt", map_location=device, weights_only=True)["state"]
    )
    result["spice"] = check_spice(trainer, average, spice, checks, spice_offset(average))
    # The errors on clusters with the same function as for the earlier models.
    # It uses the main head, whose energy offsets for the clusters are fitted here.
    clusters["train"].cluster_head = False
    offset = cluster_offset(average)
    for part in ("valid", "test", "unseen"):
        if graphs[part]:
            result["after"][part] = score(average, graphs[part], offset, 4, device)
            print("after", part, json.dumps(result["after"][part], indent=1), flush=True)
    result["dimers"] = dimer_energies(average, long_range, args.dimers, device)
    (args.out / "result.json").write_text(json.dumps(result, indent=1))
    print(f"largest GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
