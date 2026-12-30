"""Splits of the Splinter dimers by molecule."""

import re

import numpy as np

# Molecules that are also in our own SAPT(DFT) set. They are always held out, so that set stays a real test.
OWN_MOLECULES = {"c1ccccc1", "Cc1ccccc1", "CCxdOXO", "CO"}


def molecule_names(monomer_names):
    """Monomer names without the number that tells conformers of one molecule apart."""
    return np.array([re.sub(r"-\d+$", "", str(name)) for name in monomer_names])


def split_molecules(monomer_names, validation=0.10, test=0.15, seed=0):
    """0 (train), 1 (validation) or 2 (test) for every monomer name; conformers stay together."""
    base = molecule_names(monomer_names)
    unique = np.unique(base)
    draw = dict(zip(unique, np.random.default_rng(seed).random(len(unique)), strict=True))
    part = {
        m: 2 if m in OWN_MOLECULES or u < test else 1 if u < test + validation else 0 for m, u in draw.items()
    }
    return np.array([part[m] for m in base])


def split_dimers(monomers, monomer_split):
    """A dimer belongs to the most held-out of its two molecules: training dimers contain no held-out one."""
    return monomer_split[monomers].max(axis=1)
