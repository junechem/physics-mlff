#!/usr/bin/env python3
"""Fit the volume ratios to the SAPT0 dispersion energies of Splinter (docs/DESIGN.md, training step 3).

Trains on dimers of training molecules, keeps the state with the best validation error, and reports the ratio
model / reference for held-out molecules, separately for separated and contact pairs. The model is then
compared with our own SAPT(DFT) dimers, with one global scale.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from ase.io import read

from physmlff.splinter import molecule_names, split_dimers, split_molecules
from physmlff.terms import dispersion_pairs
from physmlff.units import KCAL
from physmlff.volumes import VolumeNetwork


class Dimers:
    """All dimers as flat tensors on one device, cut into batches on demand."""

    def __init__(self, numbers, positions, start, n_first, energy, device):
        self.numbers = torch.as_tensor(numbers, device=device).long()
        self.positions = torch.as_tensor(positions, device=device, dtype=torch.float32)
        self.start, self.n_first = (torch.as_tensor(a, device=device).long() for a in (start, n_first))
        self.energy = torch.as_tensor(energy, device=device, dtype=torch.float32)

    def batch(self, index):
        """Positions, numbers, pairs inside molecules, pairs between them, and the dimer each of these is in."""
        size = self.start[index + 1] - self.start[index]
        n = int(size.max())
        slot = torch.arange(n, device=index.device)
        present = slot < size[:, None]
        atoms = (self.start[index][:, None] + slot)[present]
        flat = torch.zeros_like(present, dtype=torch.long)
        flat[present] = torch.arange(len(atoms), device=index.device)
        first = slot < self.n_first[index][:, None]
        i, j = torch.triu_indices(n, n, 1, device=index.device)
        real, same = present[:, j], first[:, i] == first[:, j]
        (d, k), (e, m) = (real & same).nonzero(as_tuple=True), (real & ~same).nonzero(as_tuple=True)
        inside, between = (flat[d, i[k]], flat[d, j[k]]), (flat[e, i[m]], flat[e, j[m]])
        return self.positions[atoms], self.numbers[atoms], inside, between, e


def predict(model, data, index):
    """Dispersion energy of each dimer, volume ratios and corrections."""
    x, z, inside, between, owner = data.batch(index)
    v, correction = model(x, z, inside)
    pair = dispersion_pairs(x, z, v, between, damping=model.damping, c8=model.c8)
    return x.new_zeros(len(index)).index_add(0, owner, pair), correction


@torch.no_grad()
def predict_all(model, data, index, size=256):
    return torch.cat([predict(model, data, part)[0] for part in index.split(size)])


def load_splinter(path, level):
    raw = np.load(path)
    data = {k: raw[k] for k in raw.files}
    which = list(data["levels"]).index(level)
    parts = {name: data["energies"][:, which, k] / KCAL for k, name in enumerate(data["components"])}
    return data, parts


def load_own(folder):
    """Our SAPT(DFT) dimers in the same layout; monomer 1 comes first in every file."""
    frames = [(path.stem, a) for path in sorted(Path(folder).glob("*.xyz")) for a in read(path, ":")]
    size = [len(a) for _, a in frames]
    return {
        "numbers": np.concatenate([a.numbers for _, a in frames]),
        "positions": np.concatenate([a.positions for _, a in frames]),
        "start": np.cumsum([0] + size),
        "n_first": np.array([(a.arrays["molecule"] == 0).sum() for _, a in frames]),
        "energy": np.array([a.info["sapt_dispersion"] for _, a in frames]) / KCAL,
        "molecule": np.array([name for name, _ in frames]),
        "contact": np.array([a.info["set"] == "close" for _, a in frames]),
    }


def summary(model, reference):
    """Ratio of the sums, and the relative root-mean-square error."""
    error = (model - reference) / reference
    return {
        "ratio": round(float(model.sum() / reference.sum()), 4),
        "rms": round(float((error**2).mean() ** 0.5), 4),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("out", type=Path, help="folder for the model and the results")
    parser.add_argument("--splinter", default="data/splinter_chno.npz")
    parser.add_argument("--own", default="data/sapt")
    parser.add_argument("--level", default="aug", help="energy group of Splinter")
    parser.add_argument("--c8", type=float, default=1.0)
    parser.add_argument("--learn-c8", action="store_true", help="fit the strength of the C8 part as well")
    parser.add_argument("--layers", type=int, default=3, help="0: one volume ratio per element")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--rate", type=float, default=2e-3)
    parser.add_argument(
        "--penalty", type=float, default=0.01, help="on the squared correction ln(v / v_element)"
    )
    parser.add_argument(
        "--floor", type=float, default=0.2, help="kcal/mol, added to |E| in the relative error"
    )
    parser.add_argument(
        "--max-total", type=float, default=5.0, help="kcal/mol, leave out more repulsive dimers"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.25)  # the card is shared with other programs

    raw, parts = load_splinter(args.splinter, args.level)
    reference, exchange = parts["dispersion"], parts["exchange"]
    monomer_split = split_molecules(raw["monomer_names"])
    split = split_dimers(raw["monomers"], monomer_split)
    kept = (parts["total"] <= args.max_total) & (reference < -1e-3)
    layout = (raw["numbers"], raw["positions"], raw["start"], raw["n_first"])
    data = Dimers(*layout, reference * KCAL, args.device)
    train, valid, test = (
        torch.as_tensor(np.nonzero(kept & (split == s))[0], device=args.device) for s in (0, 1, 2)
    )
    print(f"dimers: train {len(train)}, validation {len(valid)}, test {len(test)}", flush=True)
    valid_sample = valid[torch.randperm(len(valid), device=args.device)[:15000]]

    def relative(energy, index):
        target = data.energy[index]
        return (energy - target) / (target.abs() + args.floor * KCAL)

    model = VolumeNetwork(layers=args.layers, c8=args.c8, learn_c8=args.learn_c8).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.rate)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.rate, total_steps=args.steps, pct_start=0.05
    )
    best, begin = (np.inf, None), time.time()
    for step in range(1, args.steps + 1):
        index = train[torch.randint(len(train), (args.batch,), device=args.device)]
        energy, correction = predict(model, data, index)
        loss = relative(energy, index).square().mean() + args.penalty * correction.square().mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step % max(1, args.steps // 12) == 0:
            error = (
                relative(predict_all(model, data, valid_sample), valid_sample).square().mean().sqrt().item()
            )
            if error < best[0]:
                best = (error, {k: v.clone() for k, v in model.state_dict().items()})
            clock = time.time() - begin
            print(
                f"step {step} train {loss.item() ** 0.5:.4f} validation {error:.4f} {clock:.0f} s", flush=True
            )
    model.load_state_dict(best[1])
    torch.save({"state": best[1], "args": vars(args) | {"out": str(args.out)}}, args.out / "volumes.pt")

    elements = {
        s: round(model.log_element[z].exp().item(), 3) for s, z in (("H", 1), ("C", 6), ("N", 7), ("O", 8))
    }
    result = {
        "validation": best[0],
        "damping": round(model.damping.item(), 4),
        "c8": round(model.c8.item(), 3),
        "v_element": elements,
    }
    names, regions = (
        molecule_names(raw["monomer_names"]),
        {"separated": exchange < 0.1, "contact": exchange >= 1.0},
    )
    for tag, index in (("validation", valid), ("test", test)):
        energy = predict_all(model, data, index).cpu().numpy() / KCAL
        chosen = index.cpu().numpy()
        held_out = 1 if tag == "validation" else 2
        for region, member in regions.items():
            inside = member[chosen]
            e, ref = energy[inside], reference[chosen][inside]
            owner = names[raw["monomers"][chosen][inside]]
            out = monomer_split[raw["monomers"][chosen][inside]] == held_out
            ratios = {}
            for name in np.unique(owner[out]):
                mine = ((owner == name) & out).any(axis=1)
                ratios[str(name)] = round(float(e[mine].sum() / ref[mine].sum()), 3)
            off = np.abs(np.array(list(ratios.values())) - 1)
            extra = {
                "molecules": len(ratios),
                "within_10_percent": int((off < 0.1).sum()),
                "worst": round(off.max(), 3),
            }
            result[f"{tag}_{region}"] = summary(e, ref) | extra | {"by_molecule": ratios}

    own = load_own(args.own)
    layout = (own["numbers"], own["positions"], own["start"], own["n_first"])
    mine = Dimers(*layout, own["energy"] * KCAL, args.device)
    energy = (
        predict_all(model, mine, torch.arange(len(own["energy"]), device=args.device)).cpu().numpy() / KCAL
    )
    weight = 1 / (np.abs(own["energy"]) + args.floor)
    scale = float((weight**2 * energy * own["energy"]).sum() / (weight**2 * energy**2).sum())
    result["own_scale"], contact = round(scale, 4), own["contact"]
    for region, member in (("separated", ~contact), ("contact", contact)):
        by = {
            str(m): round(float(scale * energy[k].sum() / own["energy"][k].sum()), 3)
            for m in np.unique(own["molecule"])
            for k in [member & (own["molecule"] == m)]
        }
        result[f"own_{region}"] = summary(scale * energy[member], own["energy"][member]) | {"by_molecule": by}
    (args.out / "result.json").write_text(json.dumps(result, indent=1))
    print(
        json.dumps(
            {
                k: {a: b for a, b in v.items() if a != "by_molecule"} if isinstance(v, dict) else v
                for k, v in result.items()
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
