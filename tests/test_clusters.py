"""Clusters computed inside external point charges never reach the training."""

import sys
from pathlib import Path

import numpy as np
from ase.build import molecule
from ase.io import write

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import train_short_range


def test_clusters_in_point_charges_are_skipped(tmp_path, monkeypatch):
    atoms = molecule("CH3OH")
    atoms.info["REF_energy"], atoms.info["config"] = -1.0, "one"
    atoms.arrays["REF_forces"] = np.zeros((len(atoms), 3))
    atoms.arrays["molecule"] = np.zeros(len(atoms), dtype=int)
    for name in ("vacuum", "charges_field"):
        write(tmp_path / f"{name}.xyz", [atoms] * 10, format="extxyz")
    monkeypatch.setattr(train_short_range, "graph", lambda atoms, model: type("Graph", (), {})())
    atomic = {1: 0.0, 6: 0.0, 8: 0.0}
    parts = train_short_range.load_clusters(tmp_path, None, atomic, None, [])
    assert {name for rows in parts.values() for _, name in rows} == {"vacuum"}
    assert sum(len(rows) for rows in parts.values()) == 10
