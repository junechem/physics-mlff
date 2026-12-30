"""Many small systems with target energies and forces, cut into batches of one fixed size for the network.

The network's kernels are tuned again for every new number of atoms and pairs. Batches are therefore padded to a
fixed size with atoms that are far away from everything and belong to no system.
"""

from dataclasses import dataclass

import numpy as np
import torch

from .conformations import Conformations, pairs_in_blocks, ragged
from .shortrange import atom_energies


class Systems:
    """Conformations with targets: energy (eV) and forces (eV/A), and which of them count.

    ``edges`` is the number of ordered pairs of atoms within the network's cutoff, for every conformation.
    ``cluster_head`` is true if the targets have the QM level of our clusters and belong to the second head.
    """

    def __init__(self, conformations: Conformations, energy, forces, edges, energy_counts=None, force_counts=None):
        c, self.conformations, self.cluster_head = conformations, conformations, False
        device = c.positions.device
        self.energy = torch.as_tensor(np.asarray(energy), device=device).double()
        self.forces = torch.as_tensor(np.asarray(forces), device=device).float()
        self.edges = np.asarray(edges)
        self.atoms = (c.atom_start[c.entry + 1] - c.atom_start[c.entry]).cpu().numpy()
        ones = torch.ones(len(self.energy), device=device), torch.ones(len(self.forces), device=device)
        self.energy_counts = ones[0] if energy_counts is None else torch.as_tensor(energy_counts, device=device)
        self.force_counts = ones[1] if force_counts is None else torch.as_tensor(force_counts, device=device)

    def __len__(self):
        return len(self.energy)


def from_list(systems, cutoff, device):
    """``Systems`` from tuples (numbers, positions, molecule, energy, forces, energy_counts, force_counts)."""
    z, x, m, e, f, we, wf = zip(*systems, strict=True)
    start = np.cumsum([0] + [len(a) for a in z])
    edges = [int((np.linalg.norm(a[:, None] - a[None], axis=-1) < cutoff).sum()) - len(a) for a in x]
    conformations = Conformations(
        np.concatenate(z),
        start,
        np.zeros((0, 2)),
        np.zeros(len(z) + 1),
        np.arange(len(z)),
        start,
        np.concatenate(x).astype(np.float32),
        np.concatenate(m),
        device,
    )
    counts = np.asarray(we, dtype=np.float32), np.concatenate(wf).astype(np.float32)
    return Systems(conformations, np.array(e), np.concatenate(f), edges, *counts)


@dataclass
class Batch:
    """Atoms of all systems one after the other; the padding atoms at the end are not included in ``n``."""

    positions: torch.Tensor
    elements: torch.Tensor
    edges: torch.Tensor
    n: int
    owner: torch.Tensor  # system of every atom
    molecule: torch.Tensor  # molecule of every atom, counted through the batch
    several: torch.Tensor  # for every molecule: its system has more than one
    size: torch.Tensor  # atoms in every system
    numbers: torch.Tensor
    energy: torch.Tensor
    forces: torch.Tensor
    energy_counts: torch.Tensor
    force_counts: torch.Tensor
    source: torch.Tensor  # which of the sets a system comes from
    cluster_head: torch.Tensor | None  # for every atom, padding included; None if no set needs the second head


def make_batch(parts, element_index, cutoff, n_atoms, n_edges):
    """One batch from pairs (Systems, indices), padded to ``n_atoms`` atoms and ``n_edges`` ordered pairs."""
    collected = {k: [] for k in ("x", "z", "m", "size", "e", "f", "we", "wf", "source")}
    for k, (data, index) in enumerate(parts):
        c = data.conformations
        index = torch.as_tensor(index, device=c.positions.device).long()
        entry = c.entry[index]
        size = c.atom_start[entry + 1] - c.atom_start[entry]
        atoms, _ = ragged(c.position_start[index], size)
        kinds, _ = ragged(c.atom_start[entry], size)
        values = (c.positions[atoms], c.numbers[kinds], c.molecule[kinds], size, data.energy[index])
        values += (data.forces[atoms], data.energy_counts[index], data.force_counts[atoms])
        for name, value in zip(collected, (*values, torch.full_like(size, k)), strict=True):
            collected[name].append(value)
    x, z, m, size, e, f, we, wf, source = (torch.cat(v) for v in collected.values())
    n, device = len(x), x.device
    owner = torch.repeat_interleave(torch.arange(len(size), device=device), size)
    i, j = pairs_in_blocks(size)
    near = (x[i] - x[j]).square().sum(1) < cutoff**2
    i, j = i[near], j[near]
    pad_atoms, pad_edges = n_atoms - n, n_edges - 2 * len(i)
    if pad_atoms < 2 or pad_edges < 0:
        raise ValueError("the systems do not fit into the batch")
    # Padding atoms sit 100 A from each other; pairs between two of them are beyond the cutoff and do nothing.
    away = x.new_zeros(pad_atoms, 3)
    away[:, 0] = 1e4 + 100.0 * torch.arange(pad_atoms, device=device)
    pad = torch.arange(pad_edges, device=device) % 2
    edges = torch.stack([torch.cat([i, j, n + pad]), torch.cat([j, i, n + 1 - pad])])
    label = owner * (int(m.max()) + 1) + m
    names, molecule = torch.unique(label, return_inverse=True)
    system = names // (int(m.max()) + 1)
    several = torch.bincount(system, minlength=len(size))[system] > 1
    elements = torch.cat([element_index[z], element_index[z[:1]].expand(pad_atoms)])
    second = None
    if any(data.cluster_head for data, _ in parts):
        by_set = torch.tensor([data.cluster_head for data, _ in parts], device=device)
        second = torch.cat([by_set[source][owner], torch.zeros(pad_atoms, dtype=torch.bool, device=device)])
    targets = (e, f, we, wf, source, second)
    return Batch(torch.cat([x, away]), elements, edges, n, owner, molecule, several, size, z, *targets)


def evaluate(model, batch: Batch, training=False, forces=True):
    """Energy of every system and, if wanted, the forces on all atoms."""
    x = batch.positions.detach().requires_grad_(forces)
    with torch.set_grad_enabled(training or forces):
        e = atom_energies(model, x, batch.elements, batch.edges, batch.cluster_head)[: batch.n]
        energy = torch.zeros(len(batch.size), device=e.device, dtype=torch.float64)
        energy = energy.index_add(0, batch.owner, e.double())
        if not forces:
            return energy, None
        force = -torch.autograd.grad(e.sum(), x, create_graph=training)[0][: batch.n]
    return energy, force


def fill(order, atoms, edges, n_atoms, n_edges, start):
    """End of the longest run order[start:end] that fits into the given numbers of atoms and pairs."""
    window = order[start : start + n_atoms]
    fits = (np.cumsum(atoms[window]) <= n_atoms) & (np.cumsum(edges[window]) <= n_edges)
    return start + int(fits.argmin() if not fits.all() else len(window))
