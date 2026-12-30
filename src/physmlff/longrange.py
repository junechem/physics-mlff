"""All explicit terms between molecules in one module: Coulomb, induction and dispersion.

The two networks inside are fitted beforehand (scripts/train_induction.py, scripts/calibrate_dispersion.py) and
stay fixed. Everything is differentiable, so forces include the change of charges and volumes with geometry.
"""

import torch
from torch import nn

from .induction import InductionNetwork, external_potential
from .terms import coulomb, coulomb_pairs, dispersion, dispersion_pairs
from .volumes import VolumeNetwork


class LongRange(nn.Module):
    """Energies (eV) of a cluster of molecules, optionally inside a field of external point charges."""

    def __init__(self, induction, volumes, iterations=4):
        super().__init__()
        self.induction, self.volumes, self.iterations = induction, volumes, iterations
        self.requires_grad_(False)

    def forward(self, positions, numbers, molecule, bonds, sites=None, site_charges=None):
        """Dictionary of energies. The induction energy contains its own cost and the external field."""
        i, j = torch.triu_indices(len(numbers), len(numbers), 1, device=numbers.device)
        same = molecule[i] == molecule[j]
        inside, between = (i[same], j[same]), (i[~same], j[~same])
        external = None if sites is None else external_potential(positions, site_charges, sites)
        out = self.induction(
            positions, numbers, inside, bonds, between, external=external, iterations=self.iterations
        )
        volume, _ = self.volumes(positions, numbers, inside)
        energies = {
            "coulomb": coulomb(positions, out.charges, between),
            "induction": out.bond_energy.sum() + out.atom_energy.sum(),
            "dispersion": dispersion(
                positions, numbers, volume, between, damping=self.volumes.damping, c8=self.volumes.c8
            ),
        }
        if external is not None:
            energies["external"] = (out.charges * external[0]).sum()
        return energies

    def batched(self, positions, numbers, inside, between, bonds, owner, count):
        """Coulomb, induction and dispersion energy, shape (count, 3), of many separate systems at once.

        ``owner`` is the system of every atom; ``inside`` and ``between`` are the pairs of atoms of the same and of
        different molecules of one system.
        """
        o = self.induction(positions, numbers, inside, bonds, between, iterations=self.iterations)
        v, _ = self.volumes(positions, numbers, inside)
        pair_owner, zero = owner[between[0]], positions.new_zeros(count)
        disp = dispersion_pairs(
            positions, numbers, v, between, damping=self.volumes.damping, c8=self.volumes.c8
        )
        parts = (
            zero.index_add(0, pair_owner, coulomb_pairs(positions, o.charges, between)),
            zero.index_add(0, owner[bonds[:, 0]], o.bond_energy).index_add(0, owner, o.atom_energy),
            zero.index_add(0, pair_owner, disp),
        )
        return torch.stack(parts, 1)

    def energy_and_forces(self, positions, *args, **kwargs):
        """Total energy, forces, and the separate energies."""
        x = positions.detach().requires_grad_()
        with torch.enable_grad():
            parts = self(x, *args, **kwargs)
            energy = sum(parts.values())
        return energy.detach(), -torch.autograd.grad(energy, x)[0], {k: v.detach() for k, v in parts.items()}


def load_long_range(induction_file, volume_file, device="cpu", iterations=4):
    """Both fitted networks from their files, in double precision."""
    saved = torch.load(induction_file, map_location=device, weights_only=True)
    a = saved["args"]
    induction = InductionNetwork(a["form"], a["atomic_dipoles"], a["channels"], a["layers"])
    induction.load_state_dict(saved["state"])
    saved = torch.load(volume_file, map_location=device, weights_only=True)
    volumes = VolumeNetwork(layers=saved["args"]["layers"])
    volumes.load_state_dict(saved["state"])
    return LongRange(induction, volumes, iterations).double().to(device)
