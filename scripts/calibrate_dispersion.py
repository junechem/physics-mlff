#!/usr/bin/env python3
"""Carry the dispersion model over from SAPT0 to SAPT(DFT) with our own dimers.

Compares three corrections of ln v on top of a trained model: one number for all atoms (a global scale), one
number per element, and a linear function of the network's atom features with a ridge penalty. Every number
printed is for molecules that were left out of the fit: one molecule at a time, then a whole family at a time.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from train_dispersion import Dimers, load_own, summary

from physmlff.terms import dispersion_pairs
from physmlff.units import KCAL
from physmlff.volumes import VolumeNetwork

FAMILIES = {
    "aromatics": ["benzene", "toluene", "cumene"],
    "alcohols": ["methanol", "1_butanol", "2_butanol", "2_propanol", "cyclohexanol", "cyclohexanol2"],
    "esters": ["butyl_acetate", "methyl_acetate", "methyl_propanoate"],
    "ketones": ["acetone", "butanone"],
    "amides": ["dimethylformamide", "n_methylacetamide", "n_methylformamide"],
}


class Calibration:
    """Dispersion energies of all own dimers, with a correction of ln v that is linear in given features."""

    def __init__(self, model, own):
        self.reference = torch.as_tensor(own["energy"])
        data = Dimers(own["numbers"], own["positions"], own["start"], own["n_first"], own["energy"], "cpu")
        with torch.no_grad():
            x, z, inside, self.pairs, self.owner = data.batch(torch.arange(len(own["energy"])))
            self.log_v = (model(x, z, inside)[0]).log().double()
            hidden = model.features(x, z, inside).double()
        self.x, self.z = x.double(), z
        self.damping, self.c8 = model.damping.item(), model.c8.item()
        elements = torch.stack([(z == e).double() for e in (1, 6, 7, 8)], dim=1)
        hidden = (hidden - hidden.mean(0)) / hidden.std(0).clamp_min(1e-6)
        self.features = {
            "global": torch.ones(len(z), 1, dtype=torch.float64),
            "element": elements,
            "network": torch.cat(
                [torch.ones(len(z), 1, dtype=torch.float64), hidden / hidden.shape[1] ** 0.5], 1
            ),
        }

    def energy(self, kind, w):
        v = torch.exp(self.log_v + self.features[kind] @ w)
        pair = dispersion_pairs(self.x, self.z, v, self.pairs, damping=self.damping, c8=self.c8)
        return torch.zeros_like(self.reference).index_add(0, self.owner, pair) / KCAL

    def fit(self, kind, used, ridge):
        """Weights from the dimers in ``used``. The constant of the network correction is not penalized."""
        w = torch.zeros(self.features[kind].shape[1], dtype=torch.float64, requires_grad=True)
        free = torch.zeros_like(w)
        if kind == "network":
            free[1:] = 1
        optimizer = torch.optim.LBFGS([w], max_iter=60, line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            error = (self.energy(kind, w) - self.reference) / (self.reference.abs() + 0.2)
            loss = error[used].square().mean() + ridge * (free * w).square().sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        return w.detach()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", type=Path, help="folder written by train_dispersion.py")
    parser.add_argument("--own", default="data/sapt")
    parser.add_argument("--ridge", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2])
    args = parser.parse_args()
    saved = torch.load(args.model / "volumes.pt", map_location="cpu", weights_only=False)
    model = VolumeNetwork(layers=saved["args"]["layers"])
    model.load_state_dict(saved["state"])
    own = load_own(args.own)
    problem = Calibration(model, own)
    name, contact, reference = own["molecule"], own["contact"], own["energy"]
    single = {m: [m] for m in np.unique(name)}
    single["cyclohexanol"] = single["cyclohexanol2"] = ["cyclohexanol", "cyclohexanol2"]  # the same molecule
    results = {}
    settings = [("global", 0.0), ("element", 0.0)] + [("network", r) for r in args.ridge]
    for kind, ridge in settings:
        for left_out, groups in (("molecule", single), ("family", FAMILIES)):
            predicted = np.full(len(name), np.nan)
            for members in groups.values():
                out = np.isin(name, members)
                w = problem.fit(kind, torch.as_tensor(~out), ridge)
                predicted[out] = problem.energy(kind, w).detach().numpy()[out]
            line = {}
            for region, mask in (("separated", ~contact), ("contact", contact)):
                mask = mask & np.isfinite(predicted)
                ratio = {
                    str(m): round(float(predicted[k].sum() / reference[k].sum()), 3)
                    for m in np.unique(name[mask])
                    for k in [mask & (name == m)]
                }
                line[region] = summary(predicted[mask], reference[mask]) | {"by_molecule": ratio}
            results[f"{kind} {ridge:g}, {left_out} left out"] = line
            short = {k: (v["ratio"], v["rms"]) for k, v in line.items()}
            worst = {
                k: sorted(v["by_molecule"].items(), key=lambda t: abs(t[1] - 1))[-2:] for k, v in line.items()
            }
            print(f"{kind:8s} {ridge:7g} {left_out:9s} {short} worst {worst}", flush=True)
    (args.model / "calibration.json").write_text(json.dumps(results, indent=1))

    # The correction per element is part of the model already: it is a shift of ln v_element.
    shift = problem.fit("element", torch.ones(len(name), dtype=torch.bool), 0.0)
    with torch.no_grad():
        model.log_element[[1, 6, 7, 8]] += shift.float()
    values = {
        s: round(model.log_element[z].exp().item(), 3) for s, z in (("H", 1), ("C", 6), ("N", 7), ("O", 8))
    }
    torch.save({"state": model.state_dict(), "args": saved["args"]}, args.model / "volumes_sapt_dft.pt")
    print(
        f"fitted to all own dimers: v_element {values}, damping {problem.damping:.3f}, "
        f"C8 strength {problem.c8:.3f}"
    )
    print("share of the dispersion from pairs without H, with one H, with two H; mean v of C and H")
    final = Calibration(model, own)
    v = final.log_v.exp()
    pair = dispersion_pairs(final.x, final.z, v, final.pairs, damping=final.damping, c8=final.c8)
    hydrogens = (final.z[final.pairs[0]] == 1).long() + (final.z[final.pairs[1]] == 1).long()
    first = torch.as_tensor(np.cumsum([0] + list(np.diff(own["start"])))[:-1])
    dimer_of_atom = torch.bucketize(torch.arange(len(v)), first, right=True) - 1
    for m in np.unique(name):
        mine = torch.as_tensor(name == m)
        share = [
            pair[mine[final.owner] & (hydrogens == k)].sum() / pair[mine[final.owner]].sum() for k in range(3)
        ]
        atoms = mine[dimer_of_atom]
        mean = [v[atoms & (final.z == e)].mean() for e in (6, 1)]
        print(
            f"  {m:20s}" + " ".join(f"{s:6.2f}" for s in share) + "   " + " ".join(f"{s:5.2f}" for s in mean)
        )


if __name__ == "__main__":
    main()
