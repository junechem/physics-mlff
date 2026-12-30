# Design

This is the original design, written before any training (December 2026). Later changes are recorded in
[DECISIONS.md](DECISIONS.md) and not edited in here silently.

## 1. Goal

A force field for neutral molecular liquids that gets density **and** heat of vaporization right because the
underlying interactions are right: contact pairs, separated pairs, and many molecules packed together.

Total energies and forces of clusters determine the *sum* of the interactions well. They cannot separate
charges, dispersion and repulsion, because many combinations fit equally well. The central idea is therefore
to fit each long-range term to data that contains only that term.

## 2. Energy

    E = E_sr + E_coul + E_pol + E_disp

Coulomb and dispersion act **only between different molecules**. Interactions inside a molecule belong to
the short-range network.

### Charges from bond increments

Each bond (i, j) carries an increment b_ij that moves charge from atom i to atom j. The charge of an atom is
the signed sum over its bonds:

    q_i = sum over bonds (j, i) of b_ji  -  sum over bonds (i, j) of b_ij

- Every molecule is exactly neutral, and no charge moves between molecules.
- The molecular dipole is linear in the increments: mu = sum of b_ij (r_j - r_i).
- The network output is antisymmetric, b_ij = g(h_i, h_j) - g(h_j, h_i), where h are atom features. Two
  equivalent atoms therefore have exactly zero between them.

The increment has two parts:

    b_ij = b_gas (own molecule only)  +  db_ij (neighbours present)

b_gas comes from evaluating the network on the molecule alone, and db is the change when the neighbours are
added, so db is zero for an isolated molecule by construction.

In a molecule without rings there are as many bonds as independent charges, so increments alone do not
resolve the ambiguity of buried atoms, whose charge hardly affects the outside field. A mild penalty on the
size of the increments does: among equivalent solutions it picks the smallest, most local one. Atomic charges
from a density partition are never used as targets. Only dipoles, quadrupoles and energies are.

### Coulomb energy

Charges are smeared over 1 A, erf(r / (sqrt(2) sigma)) / r, which removes the singularity at contact and
equals the point-charge interaction beyond a few angstroms. Periodic systems use an Ewald sum.

### Polarization cost

Moving charge costs energy:

    E_pol = sum over bonds of k_ij / 2 * db_ij^2

Without this term, a model with enhanced liquid-phase charges over-binds. This is the correction that SPC/E
water applies as a constant. The form is related to split-charge equilibration.

### Dispersion

    E_disp = - sum over pairs of  C6_ij / (r^6 + r0_ij^6)
    C6_i   = C6_free(element) * v_i^2
    r0_ij  = s (R_i + R_j),   R_i = R_free(element) * v_i^(1/3)
    C6_ij  = sqrt(C6_i C6_j)

v_i is the only learned number per atom. It has the meaning of the Tkatchenko-Scheffler volume ratio, but it
is fitted to dispersion energies instead of being taken from a density partition. It depends only on the
atom's own molecule. A mild penalty keeps v near 1 where the data say nothing, as for buried carbon atoms.

The geometric mean allows an Ewald sum in MD. A cutoff with an average tail correction assumes a uniform
liquid and fails at a surface.

### Short-range network

A MACE network with two layers and a 4.5 A cutoff, started from the public MACELES-OFF weights with its own
latent charges switched off. It is trained on the reference data minus the three terms above. A second,
smaller network supplies b, k and v.

## 3. Training

| Step | Fits | To |
|---|---|---|
| 1 | b_gas | dipoles and quadrupoles of single molecules (SPICE 2) |
| 2 | db, then k | dipole of a dimer or cluster minus its molecules' gas-phase dipoles (SPICE 2, own clusters), then SAPT0 induction energies (Splinter) |
| 3 | v, s | SAPT0 dispersion energies (Splinter), then one global scale to SAPT(DFT) |
| 4 | nothing: steps 1 to 3 are frozen and subtracted from the reference data | |
| 5 | short-range network | SPICE 2 subset plus liquid clusters |

Loss of step 5, with weights from the pilot:

    10 <dF_atom^2>  +  1000 <(dE / atoms)^2>  +  100 <(net dF on each molecule)^2>

The last term matters because atomic forces are dominated by bonds. The net force on a molecule contains only
the interactions between molecules.

SPICE 2 and the clusters use different functionals and basis sets, so their total energies need separate
offsets or separate output heads and are never mixed directly.

## 4. Tests, in order

1. Molecules not used in the fit: dipoles, quadrupoles, and each SAPT component, close and separated pairs.
   For hydrocarbons, the share of dispersion carried by hydrogen is checked against earlier force-field work,
   which found it clearly larger than plain Tkatchenko-Scheffler ratios give.
2. Net molecular forces on held-out clusters, and with one molecule left out of training completely.
3. Energy conservation without a thermostat.
4. Density **and** heat of vaporization of the liquids. Neither counts alone.
5. Surface tension.

Steps 1 to 3 of the training can be judged before any liquid is simulated. If they fail, the design is
revised before going on.

## 5. Known limits

- **Not reactive.** The bond list and molecule membership are fixed.
- **Induction has finite reach.** db responds to neighbours inside the network's receptive field, about 9 A.
  That is reasonable for neutral liquids and less so for ions and interfaces.
- **No polarization out of a flat molecule's plane**, because all of its charges lie in the plane. This needs
  atomic dipoles, planned for a second version.
- **No C8 or many-body dispersion.** With one scale fitted to separated benzene pairs, this form gives 1.03 of
  the SAPT(DFT) dispersion for separated pairs but only 0.77 for contact pairs (Tkatchenko-Scheffler volume
  ratios, s = 0.925). The learned v and s have to close that gap; if they cannot, the form has to change.
- **The liquid clusters carry the error of their QM level.** They were computed with wB97M-V/def2-TZVP without
  a counterpoise correction, and the pilot liquids came out too dense. Whether basis-set superposition error
  is the cause is untested. The larger basis of OMol25 is the planned check.
