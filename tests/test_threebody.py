import itertools
import math

import pytest
import torch

from physmlff.terms import free_atom
from physmlff.threebody import three_body
from physmlff.units import BOHR, HARTREE


@pytest.fixture
def system():
    generator = torch.Generator().manual_seed(3)
    centres = torch.tensor([[0.0, 0, 0], [4.2, 0, 0], [1.5, 4.0, 0], [2.0, 1.5, 4.1]], dtype=torch.float64)
    x = (centres[:, None] + torch.randn(4, 3, 3, dtype=torch.float64, generator=generator) * 0.7).reshape(-1, 3)
    numbers = torch.tensor([8, 6, 1] * 4)
    v = 0.6 + 0.3 * torch.rand(12, dtype=torch.float64, generator=generator)
    return x, numbers, v, torch.arange(4).repeat_interleave(3)


def triple_loop(x, numbers, v, molecule, damping, box=None):
    c6_free, r_free, _ = free_atom(numbers)
    c6, radius = c6_free / (HARTREE * BOHR**6) * v**2, damping * r_free * v ** (1 / 3)
    total = 0.0
    for i, j, k in itertools.combinations(range(len(x)), 3):
        if len({int(molecule[a]) for a in (i, j, k)}) < 3:
            continue
        sides = [x[i] - x[j], x[j] - x[k], x[k] - x[i]]
        if box is not None:
            sides = [s - box * torch.round(s / box) for s in sides]
        a, b, c = sides
        lengths = [float(s.norm()) for s in sides]
        cosines = -float(a @ b) * float(b @ c) * float(c @ a) / math.prod(lengths) ** 2
        damp = 1.0
        for length, (p, q) in zip(lengths, ((i, j), (j, k), (k, i)), strict=True):
            damp *= length**6 / (length**6 + float(radius[p] + radius[q]) ** 6)
        c9 = math.sqrt(float(c6[i] * c6[j] * c6[k])) * BOHR**9
        total += c9 * (1 + 3 * cosines) / math.prod(lengths) ** 3 * damp
    return HARTREE * total


def test_matrix_product_equals_the_sum_over_triples(system):
    x, numbers, v, molecule = system
    reference = triple_loop(x, numbers, v, molecule, 0.7)
    assert abs(reference) > 1e-6
    assert float(three_body(x, numbers, v, molecule, 0.7)) == pytest.approx(reference, rel=1e-9)


def test_periodic_box(system):
    x, numbers, v, molecule = system
    box = torch.tensor([40.0, 40.0, 40.0], dtype=torch.float64)
    moved = x + torch.tensor([39.0, 0.0, 0.0]) * (molecule[:, None] % 2)  # neighbours through the boundary
    small = three_body(moved, numbers, v, molecule, 0.7, box=box, cutoff=13.0)
    assert float(small) == pytest.approx(triple_loop(moved, numbers, v, molecule, 0.7, box), rel=1e-9)
    with pytest.raises(ValueError):
        three_body(x, numbers, v, molecule, 0.7, box=box, cutoff=15.0)


def test_two_molecules_have_none(system):
    x, numbers, v, molecule = system
    assert float(three_body(x[:6], numbers[:6], v[:6], molecule[:6], 0.7)) == 0.0


def test_three_equal_atoms_in_a_triangle_repel():
    x = 4.0 * torch.tensor([[0.0, 0, 0], [1, 0, 0], [0.5, math.sqrt(3) / 2, 0]], dtype=torch.float64)
    energy = three_body(x, torch.tensor([6, 6, 6]), torch.ones(3, dtype=torch.float64), torch.arange(3), 0.0)
    assert float(energy) == pytest.approx(HARTREE * 46.6**1.5 * (BOHR / 4) ** 9 * (1 + 3 / 8), rel=1e-9)


def test_forces(system):
    x, numbers, v, molecule = system
    y = x.clone().requires_grad_()
    gradient = torch.autograd.grad(three_body(y, numbers, v, molecule, 0.7, cutoff=5.0), y)[0]
    for atom, axis in ((0, 0), (4, 1), (11, 2)):
        step = torch.zeros_like(x)
        step[atom, axis] = 1e-4
        up, down = (float(three_body(x + s, numbers, v, molecule, 0.7, cutoff=5.0)) for s in (step, -step))
        assert float(gradient[atom, axis]) == pytest.approx((up - down) / 2e-4, rel=1e-5)
