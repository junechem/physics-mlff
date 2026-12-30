# Charges and induction: results

Training steps 1 and 2 of [DESIGN.md](DESIGN.md), December 2026. A small network looks at one molecule at a time and
gives an increment and a compliance for every bond and a polarizability for every atom. The increments make
the gas-phase charges. The induced charges and dipoles follow from the field of the neighbours.

    scripts/import_spice.py data/raw/SPICE-2.0.1.hdf5 data/spice_chno.h5
    scripts/train_charges.py runs/charges/long --steps 40000
    scripts/train_induction.py runs/induction/dipoles_energy --atomic-dipoles --energy 0.02 --steps 20000

The second line (7 minutes) fits the gas-phase part alone, as a test. The third (20 minutes) fits everything
together and is the model that is used.

**Data.** SPICE 2.0.1 has 113,986 entries; 39,032 of them contain only neutral H, C, N, O molecules. Used here are
the single molecules (9,139 different ones, 457,000 conformations) and 163,000 dimers of small molecules. About a
tenth of the molecules is held out, and with them every dimer that contains one. Our own molecules are always
held out, in SPICE and in Splinter. The quadrupoles of SPICE refer to the coordinate origin; this was confirmed
with its atomic multipoles, which add up to the total only there.

## Gas-phase charges

Dipoles of unseen SPICE molecules (39 atoms on average) are off by 14 % after 40,000 steps, and the error was still
falling. For the small polar molecules of our own set it is 0.05 to 0.14 D, or 3 to 6 %.

Charges on the nuclei are enough for this: charges fitted to a single conformation reproduce its dipole and
quadrupole almost exactly for all of our molecules in SPICE except methanol, where 4 % of the dipole and 15 % of
the quadrupole remain.

The Coulomb energy of these charges was compared with SAPT(DFT) electrostatics of our separated dimers, which
played no part in the fit. The slope is 0.85 to 1.04 for all molecules except cumene (0.74) and n-pentane (0.46),
whose electrostatic energies are below 0.02 kcal/mol.

## Induction: which form

[DESIGN.md](DESIGN.md) planned a network that sees the neighbours and predicts the induced increments, with their
cost fitted separately. It was compared with a **field response**: every bond has a compliance s, and the
induced increments minimize the energy in the field of the neighbours,

    E_ind = sum of  q_induced * potential  +  (interaction of induced charges)  +  sum over bonds of db^2 / (2 s)

so one number per bond sets both the induced dipole and its energy. The third form adds a dipole on every atom
with a polarizability alpha, in the same way.

Errors of the total dipole on held-out data (debye), and induction energies as sum of the model over sum of the
reference. Separated: closest contact above 1.3 of the sum of the van der Waals radii for Splinter; the
SAPT(DFT) set has its own labels, and the value is the mean over its 19 series (18 molecules).

| Form | Fitted to energies | Contact dimers | Vacuum clusters | Clusters in external charges | Splinter, separated | SAPT(DFT), separated |
|---|---|---|---|---|---|---|
| Nothing induced | | 0.45 | 1.2 | 2.4 | 0 | 0 |
| Neighbour network (as planned) | yes | 0.24 | 1.01 | 1.66 | 0.39 | 0.33 |
| Response of the bonds | no | 0.25 | 0.73 | 0.92 | 0.67 | 0.76 |
| Response of bonds and atoms | no | 0.22 | 0.62 | 0.74 | 0.99 | 1.06 |
| **Response of bonds and atoms** | **yes** | **0.18** | **0.57** | **0.71** | **1.05** | **1.08** |

- **Dipoles alone predict the energies.** The fourth row was fitted to dipoles and quadrupoles only and still
  gives the induction energy of separated dimers. This only works if the form is right.
- **Atomic dipoles matter.** Without them a flat molecule cannot be polarized out of its plane, and separated
  benzene pairs get half of their induction energy. They were planned for a second version and are now included.
- **The neighbour network does not carry over from dimers to clusters** and cannot see external charges.
- **Liquid clusters are real extrapolation:** 5 to 20 molecules, none of them in the training data, at a
  slightly different QM level (wB97M-V/def2-TZVP instead of wB97M-D3(BJ)/def2-TZVPPD).
- **Cost:** on five liquid clusters, three iterations leave an error of 0.2 % or less in the induction energy.

## What is missing

- **Contact pairs.** The model has only a third of the SAPT induction energy there. That energy also contains
  charge transfer and other overlap effects, which a response to a field cannot give; the energy fit leaves
  these dimers out. The short-range network has to supply the difference.
- **Alcohols** have too much induction in separated pairs (1.1 to 1.4), n-pentane too little (0.66). The energies
  concerned are small.
- **Hydrocarbons:** the induced dipole of n-pentane clusters (0.4 D) is not described at all. It does not come from
  the field of neighbouring charges, which is nearly zero.
- One training run of one seed.
