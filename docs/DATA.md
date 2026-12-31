# Data

Nothing in `data/` is tracked. All imported files use eV, angstrom and elementary charges.

## Public sets

| Set | Level | Used for | Source | Licence |
|---|---|---|---|---|
| SPICE 2.0.1, 2.0 million conformations, 37.5 GB | wB97M-D3(BJ)/def2-TZVPPD | dipoles, quadrupoles, energies, forces | [Zenodo 10975225](https://zenodo.org/records/10975225), [paper](https://arxiv.org/abs/2406.13112) | CC0 |
| Splinter, about 1.7 million dimers | SAPT0 components | induction, dispersion | [figshare 22196992](https://doi.org/10.6084/m9.figshare.22196992), [paper](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10497680/) | see figshare record |
| DES370K, dimers | CCSD(T), SAPT0 | contact energies | [Zenodo 5676266](https://zenodo.org/records/5676266) | CC BY 4.0 |
| OMol25 (later) | wB97M-V/def2-TZVPD | basis-set check, solvent clusters | [paper](https://arxiv.org/abs/2505.08762), [Hugging Face](https://huggingface.co/facebook/OMol25) | CC BY 4.0, access on request |

SPICE 2 contains no clusters of organic liquids: beyond dimers it has only water clusters and molecules in
water. OMol25 has solvent-only clusters cut from electrolyte simulations; how many contain a single species
is not known yet.

`scripts/import_spice.py` keeps the entries of SPICE 2 in which every molecule is neutral and made of H, C, N and O.
Of its 113,986 entries, 39,032 pass
(721,452 conformations): 64,226 contain other elements, 10,698 a charged molecule, and in 30 the bonds are unclear.

Splinter stores one XYZ file per dimer. Line 2 is comma-separated: title, total charge, charge of each monomer,
then four groups of five energies in kcal/mol (total, electrostatics, exchange, induction, dispersion):
jun-cc-pV(D+d)Z unscaled and scaled, then aug-cc-pV(D+d)Z unscaled and scaled. The last field is the number of atoms
of monomer 1. In the random configurations every atom was moved by up to 0.1 A, so bond lengths scatter widely
(benzene C-C 1.22 to 1.57 A); in the optimized ones they do not. `scripts/import_splinter.py` reads the 1,677,830
standard dimers and keeps the 601,974 with two neutral H, C, N, O molecules.

## Own reference data

Clusters cut from classical MD of 18 neat liquids and computed with ORCA at wB97M-V/def2-TZVP, and 30
SAPT(DFT)/def2-TZVPPD dimers per molecule (20 separated, 10 in contact). They are not published here.

    scripts/import_orca_clusters.py SOURCE data/clusters MOLECULE...
    scripts/import_sapt_dft.py      SOURCE data/sapt     MOLECULE...

| Molecule | Clusters in vacuum | In external point charges |
|---|---|---|
| benzene, toluene, n-pentane, butyl acetate, methyl propanoate, 2-butanol | 40 each | - |
| cumene | 37 | - |
| cyclohexanol (two independent sets) | 29 + 30 | - |
| 1-butanol | 6 | 34 |
| 2-propanol | 1 | 39 |
| methanol, acetic acid, acetone, butanone, methyl acetate, dimethylformamide, N-methylacetamide, N-methylformamide | - | 40 each |
| **Total** | **343** | **393** |

**Only the vacuum clusters are ever used in training.** Forces on the others include the field of the
surrounding classical charges.

The dipole of every cluster is imported as well (`REF_dipole`), as a target for the induced charges.

### Superposition error of the clusters

wB97M-V/def2-TZVP without counterpoise correction binds the clusters too strongly: the functions of the neighbours
improve the description of every molecule. The error is 0.4 to 2.7 kJ/mol per molecule (mean by liquid, first 440
molecules). In the first clusters it was below 1 % of the forces on atoms but 6 to 9 % of the net forces between
molecules, and in each of them it pulled the molecules together.

The correction is the standard counterpoise correction for whole clusters: every molecule is converged in its own basis
and in the basis of the entire cluster, energy and forces. Sums over pairs do not work; for one molecule of 2-butanol
they gave 45 % too much. `src/physmlff/counterpoise.py` is a program for only this task. It needs 2 to 10 core-minutes
per molecule, against about 250 with ORCA for one molecule of 2-butanol that takes 3 here.

    pixi run -e qm python scripts/run_counterpoise.py data/clusters corrections MOLECULE...
    scripts/apply_counterpoise.py data/clusters corrections data/clusters_cp

Against PySCF with exact integrals (kJ/mol; forces and their errors as rms in kcal/mol/A on the atoms of the molecule,
for water on all atoms; "pull" is the sum of position times net force of every molecule, in kcal/mol):

| Molecule, ghosts | Energy, PySCF | Energy, here | Force | Force error | Pull, PySCF | Pull, here |
|---|---|---|---|---|---|---|
| water, water + methane | -2.655 | -2.627 | 0.247 | 0.008 | | |
| benzene, one neighbour | -0.349 | -0.341 | 0.062 | 0.010 | -0.317 | -0.325 |
| methyl propanoate, one neighbour | -0.984 | -0.979 | 0.153 | 0.011 | -0.637 | -0.645 |
| 2-butanol, four neighbours | -2.061 | -2.052 | 0.191 | 0.007 | -2.082 | -2.087 |

Energies are 0.4 to 2.5 % too small, always in this direction. The net force on benzene is 6 % too small, the others
are within 3 %. For a whole cluster no exact reference was affordable. There the program agrees with its own finer
settings within 1 %, but ORCA with default grids gives 6 % less energy for the same molecule (-3.69 against -3.94
kJ/mol) and hardly any pull. The likely reason is ORCA's grid, which changes when ghosts are added; this is not proven.

The pull in whole clusters was checked through energies alone: all neighbours of the central molecule moved 3 % out and
in, and the slope of the superposition error compared with the forces (kcal/mol). Benzene -1.50 from energies, -1.46
from forces; butyl acetate -2.59 and -2.58; pentane -0.86 and -0.89. With a much finer grid the
pull of benzene is -1.32 and its energy 3 % smaller, so a pull is uncertain by about 10 %.
For butyl acetate and pentane the finer grid changes the pull by 1 % or less.

**The program is made for def2-TZVP.** With the diffuse functions of def2-TZVPPD the pull in whole clusters depends on
the grid (pentane: -1.50, with the finer grid -0.55, from energies -0.66), and benzene does not converge reliably.
Isolated dimers work.

The sum of all forces must be zero and is checked for every molecule. One of the first 3,300 failed (0.39 kcal/mol/A,
all others below 0.03): a grid point with a large weight lay 0.03 A from the nucleus of a neighbour without grid
points of its own. `run_counterpoise.py` repeats such molecules with grid points on more neighbours, which gave 0.006.

### Superposition error in SPICE

SPICE is not corrected for superposition error either. On the same geometries, its basis def2-TZVPPD against ours, sum
over both molecules (150 dimers of our molecules in contact, ten per pair, pull along the line between the centres):

| Dimers | Energy, ratio | Pull, ratio |
|---|---|---|
| 2-butanol | 0.17 | 0.17 |
| acetone, methyl acetate, methyl propanoate with themselves | 0.23 to 0.34 | 0.24 to 0.32 |
| benzene, toluene or pentane with acetone or methyl acetate | 0.31 to 0.61 | 0.35 to 0.39 |
| benzene, toluene, pentane among themselves | 0.85 to 1.07 | 0.52 to 0.80 |

The larger basis removes most of the error between polar molecules, but little of it between nonpolar ones. SPICE is
used as it is: a network trained on it together with corrected clusters reproduces the weaker pull of these clusters
([SHORT_RANGE.md](SHORT_RANGE.md)).

## Pretrained model

MACELES-OFF (small) from [ChengUCB/les_fit](https://github.com/ChengUCB/les_fit)
([paper](https://arxiv.org/abs/2507.14302)). The repository states no licence for the weights, and the related
MACE-OFF models are for academic use only, so neither the weights nor models derived from them are
distributed here.
