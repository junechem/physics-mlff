"""Subtracting superposition error from cluster labels."""

import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.units import Bohr, Hartree

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from apply_counterpoise import correct


def error(x):
    """Toy superposition error, quadratic in one distance: energy and gradient (hartree, bohr)."""
    d = (x[1] - x[0]) / Bohr
    r = np.linalg.norm(d)
    slope = 2 * 0.01 * (r - 8) * d / r
    return -0.3 + 0.01 * (r - 8) ** 2, np.array([-slope, slope])


def corrected(x):
    """Two atoms with zero labels, corrected for the toy error of two molecules."""
    atoms = Atoms("He2", x)
    atoms.info["REF_energy"], atoms.arrays["REF_forces"] = 0.0, np.zeros((2, 3))
    return correct(atoms, [error(x), error(x)])


def test_corrected_forces_belong_to_the_corrected_energy():
    x = np.array([[0.0, 0, 0], [3.0, 0.5, 0]])
    h = 1e-4
    up, down = x.copy(), x.copy()
    up[1, 0] += h
    down[1, 0] -= h
    slope = (corrected(up).info["REF_energy"] - corrected(down).info["REF_energy"]) / (2 * h)
    out = corrected(x)
    assert np.isclose(out.arrays["REF_forces"][1, 0], -slope, rtol=1e-6)
    assert np.isclose(out.info["REF_energy"], -2 * error(x)[0] * Hartree)
