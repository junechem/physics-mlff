"""Three-molecule energies as training data for the short-range network.

The three-molecule energy is E(ABC) - E(AB) - E(AC) - E(BC) + E(A) + E(B) + E(C). Energies of whole clusters fix only
the sum of this part and the pair energies; a network can get the sum right with errors in both. These data, together
with CCSD(T) dimers, fix the parts separately.
"""

from pathlib import Path

import numpy as np
import torch
from ase.io import read

from .systems import evaluate, from_list
from .topology import find_bonds, molecule_index
from .units import KCAL

SUBSETS = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]
SIGNS = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0])


def load_trimers(folder, leave_out=(), every=10):
    """Training and validation trimers; every tenth of each liquid is for validation, molecules to leave out are in none."""
    train, valid = [], []
    for path in sorted(Path(folder).glob("*.xyz")):
        if path.stem not in leave_out:
            for k, atoms in enumerate(read(path, ":")):
                (valid if k % every == every - 1 else train).append(atoms)
    return train, valid


def parts(atoms):
    """Atom indices of the seven systems of a trimer, in the order of ``SUBSETS``."""
    molecule = atoms.arrays["molecule"]
    return [np.nonzero(np.isin(molecule, s))[0] for s in SUBSETS]


def explicit_three(long_range, atoms):
    """Three-molecule energy (eV) and forces (eV/A) of the explicit terms."""
    device = next(long_range.parameters()).device
    energy, forces = 0.0, np.zeros((len(atoms), 3))
    for sign, index in zip(SIGNS, parts(atoms), strict=True):
        z, x = atoms.numbers[index], atoms.positions[index]
        bonds = find_bonds(z, x)
        integers = [
            torch.as_tensor(np.asarray(a), device=device).long()
            for a in (z, molecule_index(len(z), bonds), bonds)
        ]
        e, f, _ = long_range.energy_and_forces(torch.as_tensor(x, device=device).double(), *integers)
        energy += sign * e.item()
        forces[index] += sign * f.cpu().numpy()
    return energy, forces


class Trimers:
    """Seven systems per trimer, and the three-molecule energies and forces left for the network."""

    def __init__(self, rows, long_range, cutoff, device):
        items, energies, forces, self.names = [], [], [], [a.info.get("name", "") for a in rows]
        self.home, self.molecule, self.size = [], [], [len(a) for a in rows]
        for atoms in rows:
            e, f = explicit_three(long_range, atoms) if long_range is not None else (0.0, 0.0)
            energies.append(atoms.info["REF_three_energy"] - e)
            forces.append(atoms.arrays["REF_three_forces"] - f)
            self.home.append(parts(atoms))
            self.molecule.append(atoms.arrays["molecule"].astype(int))
            for index in self.home[-1]:
                z, x, m = atoms.numbers[index], atoms.positions[index], atoms.arrays["molecule"][index]
                items.append(
                    (z, x, np.unique(m, return_inverse=True)[1], 0.0, np.zeros_like(x), 0.0, np.zeros(len(z)))
                )
        self.systems = from_list(items, cutoff, device)
        self.energy = torch.tensor(energies, device=device).double()
        self.forces = [torch.as_tensor(f, device=device).float() for f in forces]
        self.sign = torch.as_tensor(SIGNS, device=device)
        self.device = device

    def __len__(self):
        return len(self.energy)

    def index(self, pick):
        """Positions in ``systems`` of the seven systems of every chosen trimer."""
        return (7 * np.asarray(pick)[:, None] + np.arange(7)).ravel()

    def errors(self, pick, energy, force):
        """Errors of the energies (eV), atomic forces and forces on whole molecules, for a batch made with ``index``.

        ``energy`` and ``force`` are those of the systems of these trimers only, in the same order.
        """
        miss = (energy.reshape(-1, 7) * self.sign).sum(1) - self.energy[
            torch.as_tensor(pick, device=self.device)
        ]
        home, sign, molecule, start = [], [], [], 0
        for count, k in enumerate(pick):
            home.append(np.concatenate(self.home[k]) + start)
            sign.append(np.repeat(SIGNS, [len(i) for i in self.home[k]]))
            molecule.append(self.molecule[k] + 3 * count)
            start += self.size[k]
        home, molecule = (torch.as_tensor(np.concatenate(v), device=self.device) for v in (home, molecule))
        sign = torch.as_tensor(np.concatenate(sign), device=self.device).to(force.dtype)
        three = force.new_zeros(start, 3).index_add(0, home, force * sign[:, None])
        d = three - torch.cat([self.forces[k] for k in pick])
        return miss, d, d.new_zeros(3 * len(pick), 3).index_add(0, molecule, d)


def trimer_errors(trainer, model, data, size=2):
    """Root-mean-square errors on all trimers of ``data``: energy and forces in kcal/mol and kcal/mol/A."""
    found = []
    for k in range(0, len(data), size):
        pick = np.arange(k, min(k + size, len(data)))
        energy, force = evaluate(model, trainer.batch([(data.systems, data.index(pick))]))
        found.append([v.detach() for v in data.errors(pick, energy, force)])
    miss, atom, whole = (torch.cat(v).double() / KCAL for v in zip(*found, strict=True))
    values = {"energy": miss.square().mean().sqrt(), "energy_mean": miss.mean()}
    values |= {"force": atom.square().mean().sqrt(), "molecule_force": whole.square().mean().sqrt()}
    return {k: round(v.item(), 4) for k, v in values.items()}
