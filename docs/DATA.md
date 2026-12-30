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

Only the vacuum clusters can be used directly in step 5. Forces on the others include the field of the
surrounding classical charges, so the model needs an interaction with external charges first.

The dipole of every cluster is imported as well (`REF_dipole`), as a target for the induced charges.

## Pretrained model

MACELES-OFF (small) from [ChengUCB/les_fit](https://github.com/ChengUCB/les_fit)
([paper](https://arxiv.org/abs/2507.14302)). The repository states no licence for the weights, and the related
MACE-OFF models are for academic use only, so neither the weights nor models derived from them are
distributed here.
