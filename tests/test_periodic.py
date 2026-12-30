"""The periodic sums against the cluster code, direct lattice sums and finite differences."""

import math

import pytest
import torch
from ase.build import molecule

from physmlff.induction import InductionNetwork
from physmlff.longrange import LongRange
from physmlff.periodic import PeriodicInteraction, PeriodicLongRange, dispersion_ewald
from physmlff.terms import coulomb, dispersion
from physmlff.topology import find_bonds, molecule_index
from physmlff.units import COULOMB
from physmlff.volumes import VolumeNetwork


@pytest.fixture
def liquid():
    """Three molecules, and a box that they fill about as densely as a liquid does."""
    atoms = molecule("CH3OH")
    for shift in ([0, 4.2, 0.3], [4.8, 0.5, 0.0]):
        other = molecule("CH3CHO")
        other.translate(shift)
        atoms += other
    bonds = find_bonds(atoms.numbers, atoms.positions)
    owner = torch.as_tensor(molecule_index(len(atoms), bonds))
    assert owner.max() == 2
    return torch.tensor(atoms.positions), torch.tensor(atoms.numbers), owner, torch.tensor(bonds)


@pytest.fixture
def model():
    torch.manual_seed(2)
    return LongRange(InductionNetwork("response", True, 16, 2), VolumeNetwork(16, 2), 30).double()


def box(*sides):
    return torch.tensor(sides, dtype=torch.float64)


def pairs(owner):
    i, j = torch.triu_indices(len(owner), len(owner), 1)
    same = owner[i] == owner[j]
    return (i[same], j[same]), (i[~same], j[~same])


def test_large_box_gives_the_cluster_with_the_known_correction(liquid):
    x, _, owner, _ = liquid
    inside, between = pairs(owner)
    torch.manual_seed(0)
    q = torch.randn(len(x), dtype=torch.float64) * 0.3
    for m in range(3):
        q[owner == m] -= q[owner == m].mean()
    side = 60.0  # what is left after the correction falls as 1 / side^5
    periodic = PeriodicInteraction(x, box(side, side, side), inside, largest=6.0)
    energy = periodic.energy(q, torch.zeros_like(x))
    assert energy.item() == pytest.approx(0.5 * (q * periodic.potential(q)).sum().item(), abs=1e-9)
    total = q @ x
    correction = -2 * math.pi / (3 * side**3) * COULOMB * total.square().sum()
    assert energy.item() == pytest.approx((coulomb(x, q, between) + correction).item(), abs=2e-5)


def test_field_is_the_gradient_and_dipoles_are_reciprocal(liquid):
    x, _, owner, _ = liquid
    inside, _ = pairs(owner)
    torch.manual_seed(0)
    q, p, p2 = torch.randn(len(x)).double(), torch.randn(len(x), 3).double(), torch.randn(len(x), 3).double()
    q -= q.mean()
    part = PeriodicInteraction(x, box(12.0, 13.0, 11.0), inside, largest=6.0)
    zero = torch.zeros_like(q)
    assert (q * part.potential(zero, p)).sum().item() == pytest.approx(-(p * part.field(q)).sum().item())
    assert (p2 * part.field(zero, p)).sum().item() == pytest.approx((p * part.field(zero, p2)).sum().item())
    half = 0.5 * ((q * part.potential(q, p)).sum() - (p * part.field(q, p)).sum())
    assert part.energy(q, p).item() == pytest.approx(half.item())


def test_dispersion_matches_a_direct_lattice_sum(liquid):
    x, z, owner, _ = liquid
    inside, _ = pairs(owner)
    v = torch.linspace(0.7, 1.0, len(x), dtype=torch.float64)
    sides = box(12.0, 13.0, 12.5)
    ewald = dispersion_ewald(x, z, v, sides, inside, owner, 0.7, 1.0, 6.0, beta=0.7).item()
    # Direct sum: the box with everything, against all images up to a radius, extrapolated with 1 / R^3.
    sums = []
    for n in (4, 6):
        shifts = torch.cartesian_prod(*[torch.arange(-n, n + 1)] * 3).double() * sides
        shifts = shifts[shifts.norm(dim=1) <= n * 12.0]
        total = 0.5 * dispersion(x, z, v, tuple(torch.cat(p) for p in zip(pairs(owner)[1], strict=True))) * 2
        for s in shifts:
            if s.abs().max() > 0:
                i, j = torch.meshgrid(torch.arange(len(x)), torch.arange(len(x), 2 * len(x)), indexing="ij")
                both = torch.cat([x, x + s])
                total += 0.5 * dispersion(both, z.repeat(2), v.repeat(2), (i.flatten(), j.flatten()))
        sums.append((n * 12.0, total.item()))
    (r1, e1), (r2, e2) = sums
    limit = (e2 * r2**3 - e1 * r1**3) / (r2**3 - r1**3)
    assert ewald == pytest.approx(limit, rel=2e-3)
    other = dispersion_ewald(x, z, v, sides, inside, owner, 0.7, 1.0, 5.5, beta=0.75).item()
    assert ewald == pytest.approx(other, rel=2e-3)


def test_large_box_gives_the_full_cluster_model(model, liquid):
    x, z, owner, bonds = liquid
    side = 60.0
    periodic = PeriodicLongRange(model, z, owner, bonds, cutoff=20.0, largest=5.0, iterations=30)
    parts = periodic(x, box(side, side, side))
    cluster = model(x, z, owner, bonds)
    assert parts["electrostatic"].item() == pytest.approx(
        (cluster["coulomb"] + cluster["induction"]).item(), abs=1e-4
    )
    assert parts["dispersion"].item() == pytest.approx(cluster["dispersion"].item(), rel=1e-3)


def test_forces_are_the_derivative_of_the_energy(model, liquid):
    x, z, owner, bonds = liquid
    sides = box(13.0, 13.5, 14.0)
    periodic = PeriodicLongRange(model, z, owner, bonds, cutoff=6.0, largest=5.0, iterations=30)
    _, forces, _ = periodic.energy_and_forces(x, sides)
    step = 1e-4
    for atom, axis in ((0, 0), (5, 1), (9, 2)):
        up, down = x.clone(), x.clone()
        up[atom, axis] += step
        down[atom, axis] -= step
        slope = (sum(periodic(up, sides).values()) - sum(periodic(down, sides).values())) / (2 * step)
        assert forces[atom, axis].item() == pytest.approx(-slope.item(), abs=2e-5)
    assert forces.sum(0).abs().max() < 1e-6


def test_moving_a_molecule_by_a_box_length_changes_nothing(model, liquid):
    x, z, owner, bonds = liquid
    sides = box(13.0, 13.5, 14.0)
    periodic = PeriodicLongRange(model, z, owner, bonds, cutoff=6.0)
    moved = x + (owner == 1)[:, None] * torch.tensor([13.0, 0, -14.0], dtype=torch.float64)
    a, b = periodic(x, sides), periodic(moved, sides)
    assert all(a[k].item() == pytest.approx(b[k].item(), abs=1e-9) for k in a)
