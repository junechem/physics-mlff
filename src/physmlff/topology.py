"""Bonds and molecules from geometry.

The model needs to know which atoms are bonded and which belong to the same molecule. It needs nothing
else about them: there are no atom types anywhere in this package.
"""

import numpy as np
from ase.data import covalent_radii
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def find_bonds(numbers, positions, tolerance=1.25):
    """Pairs (i < j) closer than ``tolerance`` times the sum of their covalent radii, shape (n_bonds, 2)."""
    radii = covalent_radii[np.asarray(numbers)]
    x = np.asarray(positions, dtype=float)
    dist = np.linalg.norm(x[:, None] - x[None], axis=-1)
    i, j = np.nonzero(np.triu(dist < tolerance * (radii[:, None] + radii[None]), k=1))
    return np.stack([i, j], axis=1)


def molecule_index(n_atoms, bonds):
    """Molecule number of every atom: the connected components of the bond graph."""
    i, j = np.asarray(bonds).reshape(-1, 2).T
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(n_atoms, n_atoms))
    return connected_components(graph, directed=False)[1]
