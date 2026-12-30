"""The counterpoise program against PySCF with exact integrals and fine grids. Runs only where PySCF is installed."""

import numpy as np
import pytest

pytest.importorskip("pyscf")
from physmlff.counterpoise import Counterpoise

HARTREE_KJ = 2625.4996
# Water with a second water molecule and methane as ghosts, angstrom.
ELEMENTS = ["O", "H", "H", "O", "H", "H", "C", "H", "H", "H", "H"]
POSITIONS = np.array(
    [
        [0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0],
        [2.85, 0.05, 0.1], [3.2, 0.5, 0.8], [3.25, 0.3, -0.75],
        [-0.3, -0.6, 3.3], [-0.3, -0.6, 4.39], [0.73, -0.6, 2.94], [-0.8, 0.3, 2.94], [-0.8, -1.5, 2.94],
    ]
)  # fmt: skip
# PySCF 2.15 with grids (99, 590) and (75, 302), wB97M-V/def2-TZVP: energy and gradient (hartree/bohr).
ENERGY = -0.0010113
GRADIENT = np.array(
    [
        [-0.0001819, -0.0001107, 0.0000251],
        [-0.000182, 0.0004578, -0.0000363],
        [0.0001237, -0.0001313, -0.0002267],
        [0.0001928, -0.0001339, -0.0000014],
        [0.0000463, 0.0000069, 0.0000084],
        [0.0000183, 0.0000012, -0.0000048],
        [0.0000208, 0.0000081, 0.0000128],
        [0.0000147, 0.0000205, 0.0000167],
        [0.0000447, -0.000084, 0.0001093],
        [-0.000099, -0.0000327, 0.0001088],
        [0.0000015, -0.0000019, -0.0000121],
    ]
)


@pytest.fixture(scope="module")
def result():
    return Counterpoise(ELEMENTS, POSITIONS, [0, 1, 2]).run()


def test_energy(result):
    assert max(result.last_steps) < 1e-4
    assert abs(result.energy - ENERGY) * HARTREE_KJ < 0.04  # 1.5 % of 2.66 kJ/mol


def test_forces(result):
    def size(g):
        return np.sqrt((g**2).sum(1).mean())

    assert size(result.gradient - GRADIENT) < 0.05 * size(GRADIENT)
    # Not zero, because the grid ends where the density is small: 0.05 now, 0.01 without that cutoff.
    assert np.linalg.norm(result.gradient.sum(0)) < 0.08 * size(GRADIENT)


def test_order_of_the_atoms_does_not_matter(result):
    order = np.array([3, 0, 6, 1, 4, 5, 2, 7, 8, 9, 10])
    own = np.nonzero(order < 3)[0]
    other = Counterpoise([ELEMENTS[i] for i in order], POSITIONS[order], own).run()
    assert abs(other.energy - result.energy) * HARTREE_KJ < 0.01
    assert abs(other.gradient - result.gradient[order]).max() < 1e-5
