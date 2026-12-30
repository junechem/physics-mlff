import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
from ase.build import molecule as build

from physmlff.units import BOHR, HARTREE

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import import_spice


@pytest.mark.parametrize(
    "smiles, charge",
    [
        ("[C:1]([H:2])([H:3])([H:4])[H:5]", 0),
        ("[N+:1]([H:2])([H:3])([H:4])[H:5]", 1),
        ("[O-:1][H:2]", -1),
        ("[C:1][N+:2](=[O:3])[O-:4]", 0),
        ("[Mg+2:1]", 2),
        ("[S--]", -2),
    ],
)
def test_formal_charge(smiles, charge):
    assert import_spice.formal_charge(smiles) == charge


def write_entry(file, name, atoms, smiles, charges, n=3):
    """A made-up entry in the layout of SPICE whose multipoles come from known point charges."""
    rng = np.random.default_rng(0)
    x = (
        np.stack([atoms.positions + 5.0 + 0.01 * rng.normal(size=atoms.positions.shape) for _ in range(n)])
        / BOHR
    )
    group = file.create_group(name)
    group["atomic_numbers"] = atoms.numbers.astype(np.int16)
    group["conformations"] = x
    group["scf_dipole"] = np.einsum("a,nai->ni", charges, x)
    group["scf_quadrupole"] = np.einsum("a,nai,naj->nij", charges, x, x)
    group["dft_total_energy"] = np.arange(n, dtype=float)
    group["dft_total_gradient"] = np.ones_like(x)
    group.create_dataset("smiles", data=[smiles], dtype=h5py.string_dtype())
    group.create_dataset("subset", data=["made up"], dtype=h5py.string_dtype())
    return x * BOHR


def test_import_keeps_neutral_entries_and_moves_the_quadrupole(tmp_path):
    water, salt = build("H2O"), build("NaCl")
    q = np.array([-0.8, 0.4, 0.4])
    with h5py.File(tmp_path / "spice.hdf5", "w") as f:
        x = write_entry(f, "water", water, "[O:1]([H:2])[H:3]", q)
        write_entry(f, "salt", salt, "[Na+:1].[Cl-:2]", [1, -1])
        write_entry(f, "ion", water, "[O-:1]([H:2])[H:3]", q)
    count, (entry,) = import_spice.read_entries(tmp_path / "spice.hdf5", ["ion", "salt", "water"])
    assert (count["kept"], count["charged"], count["other elements"]) == (1, 1, 1)
    x = x - x.mean(1, keepdims=True)
    expected = np.einsum("a,nai,naj->nij", q, x, x)
    expected -= np.trace(expected, axis1=1, axis2=2)[:, None, None] / 3 * np.eye(3)
    assert np.allclose(entry["positions"], x, atol=1e-5)
    assert np.allclose(entry["quadrupole"], expected, atol=1e-10)
    assert np.allclose(entry["dipole"], np.einsum("a,nai->ni", q, x))
    assert np.allclose(entry["forces"], -HARTREE / BOHR) and entry["energy"][2] == pytest.approx(2 * HARTREE)
    assert entry["bonds"].tolist() == [[0, 1], [0, 2]]
