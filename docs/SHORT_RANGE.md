# Short-range network: first results

> **Incomplete training.** [DESIGN.md](DESIGN.md) trains this network on SPICE 2 *and* the liquid clusters. The models on
> this page were fitted to the clusters only (and, where stated, to CCSD(T) dimers); the SPICE energies and forces
> were left out by mistake. They have in particular never seen an isolated molecule. The liquids below therefore do
> not test the design. The models marked "all clusters", those with CCSD(T) dimers and the liquids below were also trained
> on clusters computed inside external point charges, which is no longer done (decision 30). They are superseded.

Training step 5 of [DESIGN.md](DESIGN.md), December 2026. **One** network for all molecules, started from the public
MACELES-OFF (small) weights with its own latent charges switched off. It learns what is left of the energies and
forces of our liquid clusters after Coulomb, induction and dispersion are subtracted.

    scripts/train_short_range.py OUT --base MACELES-OFF_small.model --induction induction.pt \
        --volumes volumes_sapt_dft.pt --leave-out toluene methyl_propanoate

Of the 736 clusters, 528 are used for training and 62 for testing. All 80 clusters of toluene and methyl
propanoate are left out. In the clusters computed inside external point charges, 53 % of the molecules sit within
2.5 A of a charge; the smeared model charges describe that poorly, so their forces, and the energies of such
clusters, are not used. Training takes 17 minutes on an RTX 2070 SUPER.

## Net forces on molecules

Root-mean-square error in meV/A on clusters that were not trained on. The pilot trained one model per liquid, on
that liquid.

| | Benzene | Butyl acetate | Toluene (left out) | Methyl propanoate (left out) |
|---|---|---|---|---|
| Pilot, one model per liquid | 9.2 | 12.5 | - | - |
| Without explicit terms, vacuum clusters | 13.0 | 15.1 | 14.2 | 17.1 |
| With explicit terms, vacuum clusters | 10.8 | 14.8 | 11.6 | 17.2 |
| With explicit terms, all clusters | 11.1 | 13.2 | 11.3 | 14.0 |

So a molecule that was never trained on is described about as well as the others. The pilot's own models are
still slightly better for their own liquid. Forces on single atoms are less accurate with explicit terms (24
instead of 13 meV/A on the vacuum clusters), because the network has to supply the full repulsion.

## Dimers

None of these energies was used in the training. DES370K gives CCSD(T) at the basis-set limit; values are the
sum of the model over the sum of the reference for bound dimers of two equal molecules, at most 250 per
molecule. Toluene has only 8 contact dimers there and is left out.

| | Separated | Near | Contact |
|---|---|---|---|
| Acetone, butanone, methyl acetate, methyl propanoate, n-pentane | 0.97 to 1.02 | 0.96 to 1.06 | 0.95 to 1.03 |
| Benzene | 0.95 | 0.97 | 0.85 |
| Dimethylformamide | 0.99 | 1.03 | 1.06 |
| 2-butanol, 2-propanol, methanol | 0.94 to 0.99 | 1.05 to 1.10 | 1.08 to 1.17 |
| Acetic acid, N-methylformamide, N-methylacetamide | 1.01 to 1.06 | 1.11 to 1.16 | 1.11 to 1.16 |

- **Separated pairs come out right without having been trained on.** The same network without explicit terms gives
  0 to 5 % of the SAPT(DFT) energy of separated pairs.
- **Hydrogen bonds are 8 to 17 % too strong.** The functional is probably not the reason: SPICE computed the same
  dimers with a closely related functional and a basis with diffuse functions, and for 2-propanol, 2-butanol and
  N-methylacetamide in contact it agrees with CCSD(T) within 2 %. Our clusters were computed without diffuse
  functions and without a counterpoise correction, which makes contacts too strong.
- **SAPT(DFT) is not a good reference for contact pairs.** Against our own SAPT(DFT) dimers, the contact energies of
  this model look 6 to 33 % too strong (N-methylformamide 64 %), also where CCSD(T) shows no such error.

## Adding CCSD(T) dimers to the training

The same training with 12,000 additional dimers of DES370K (194 molecules), fitted to their CCSD(T) interaction
energies. No dimer contains one of our 18 molecules, so the table below is again for molecules whose dimers the
network has not seen. (Their liquid clusters are in the training, except those of methyl propanoate.)

    scripts/import_des370k.py data/raw/DES370K.zip data/des370k_chno.npz
    scripts/train_short_range.py OUT ... --ccsd-t data/des370k_chno.npz --epochs 40
    scripts/check_dimers.py OUT/short_range.pt OUT/des370k.json --base MACELES-OFF_small.model

| | Near | Contact | Error of single contact pairs (kcal/mol) |
|---|---|---|---|
| Acetone, butanone, methyl acetate, methyl propanoate, n-pentane | 0.98 to 1.05 | 0.98 to 1.03 | 0.07 to 0.17 (before: 0.12 to 0.20) |
| Benzene | 0.99 | 0.88 | 0.17 (before: 0.21) |
| Dimethylformamide | 1.01 | 1.02 | 0.17 (before: 0.27) |
| 2-butanol, 2-propanol, methanol | 1.03 to 1.05 | 1.04 to 1.08 | 0.18 to 0.32 (before: 0.32 to 0.59) |
| Acetic acid, N-methylformamide, N-methylacetamide | 1.06 to 1.10 | 1.04 to 1.09 | 0.27 to 0.53 (before: 0.51 to 0.81) |

Hydrogen-bonded contacts are now 4 to 9 % too strong instead of 8 to 17 %. Separated pairs do not change. The net
molecular force error on test clusters goes from 19.8 to 20.8 meV/A, and on the two left-out molecules from 12.7 to
13.4. The remaining error is expected if the clusters themselves over-bind, because the network still has to
reproduce their forces.

## First liquids

`scripts/run_md.py`, 298 K, 1 bar, flexible molecules, 1 fs, boxes of about 1,000 atoms. **Rough numbers:** one run of
10 ps each, averaged after 5 ps, and 30 separate molecules for 5 ps as the gas. The densities still wander by 1 to
3 %. The heats of vaporization are corrected for the different mean temperatures of liquid and gas (up to
2 kJ/mol); the gas energy of butyl acetate moved by up to 4 kJ/mol between the halves of a run.

| | Benzene density | Benzene Hvap | Butyl acetate density | Butyl acetate Hvap | Methanol density | Methanol Hvap |
|---|---|---|---|---|---|---|
| Experiment | 0.874 | 33.9 | 0.876 | 43.9 | 0.787 | 37.6 |
| Clusters only | 0.930 (+6 %) | 36.0 (+6 %) | 0.961 (+10 %) | 55.4 (+26 %) | 0.883 (+12 %) | 44.3 (+18 %) |
| Clusters and CCSD(T) dimers | 0.912 (+4 %) | 35.2 (+4 %) | 0.967 (+10 %) | 55.4 (+26 %) | 0.842 (+7 %) | 42.7 (+13 %) |

- **All three liquids are too dense and too strongly bound.** The CCSD(T) dimers help methanol, and perhaps benzene,
  where the change is within the noise. They do not help butyl acetate, which is no better than in the pilot.
- **The models follow their training data.** The inward pull between whole molecules (sum of position times net force)
  on vacuum clusters outside the training agrees with the QM forces within about 2.3 kJ/mol per molecule for all
  liquids with at least five such clusters, and within 1.5 for benzene and butyl acetate. The excess therefore
  probably comes from the QM level of the clusters, or from arrangements that the clusters do not contain. For
  methanol this could not be checked, because all its clusters are inside external charges.
- Next test: train on forces computed with diffuse functions instead of our clusters, and see whether the
  liquids change.

## One output head or two

SPICE and our vacuum clusters are at different levels of theory. Two networks were trained on the same batches with the
same seed for 10,000 steps: one with a single output, one with a separate output (head) for the clusters. In MD only
the main head (SPICE and CCSD(T)) would be used. **These are short trainings:** SPICE force errors are still far above
those of the released model, so only the comparison between columns is meaningful.

    scripts/train_combined.py OUT ... --steps 10000 [--one-head]
    scripts/evaluate.py ... [--cluster-head]

| Errors, meV/A | One head | Two heads: main | Two heads: cluster | Released model |
|---|---|---|---|---|
| Vacuum clusters, test: atoms / whole molecules | 29.7 / 15.2 | 48.5 / 18.7 | 27.8 / 15.2 | 55.1 / 24.4 |
| Vacuum clusters, two molecules left out: same | 33.6 / 15.2 | 45.9 / 18.2 | 30.1 / 15.2 | 46.5 / 25.8 |
| SPICE dimers: same | 56.4 / 43.3 | 53.1 / 38.5 | 61.4 / 44.3 | 16.9 / 26.8 |
| SPICE dimers of our molecules: same | 46.6 / 21.2 | 43.4 / 18.7 | 58.2 / 24.3 | 11.1 / 17.7 |
| SPICE single molecules: atoms | 75.3 | 72.2 | 81.1 | 50.7 |

- **Two heads are only slightly better at their own data:** the main head by 4 to 12 % on SPICE, the cluster head by 6
  to 10 % on cluster forces and not at all on the net forces between molecules.
- **The head used in MD loses the clusters:** its net forces on cluster molecules are about 20 % worse than with one head.
  The cluster labels contain basis set superposition error, so part of that difference may be an error of the labels.
- **Decision: one head.** Two are not clearly better, and with two heads the cluster data hardly reach the MD model.
  No liquids were simulated with either network.

## The released model on the same three liquids

MACELES-OFF without any training of ours, one run per liquid of at most 20 ps, same procedure as above. Rough numbers.

| | Benzene | Butyl acetate | Methanol |
|---|---|---|---|
| Density, g/mL | 0.914 (+5 %) | 0.911 (+4 %) | 0.860 (+9 %) |
| Hvap, kJ/mol | 27.7 (-18 %) | 36.8 (-16 %) | 37.2 (-1 %) |

## Without superposition error in the cluster labels

Two networks, identical in data, settings and number of steps (SPICE, 212 vacuum clusters, 12,000 CCSD(T) dimers; one
head; 64,045 steps), differ only in the cluster labels: as computed, or with the superposition error removed
([DATA.md](DATA.md)). Toluene and methyl propanoate were in neither training.

**The network learns the correction.** Inward pull (sum of position times net force) per molecule, kcal/mol, all
clusters of a liquid:

| | Labels as computed | Trained on them | Labels corrected | Trained on them |
|---|---|---|---|---|
| Benzene | -2.14 | -2.29 | -1.22 | -1.39 |
| Butyl acetate | -7.68 | -7.87 | -6.09 | -6.36 |
| Cumene | -5.33 | -5.53 | -4.15 | -4.37 |
| Cyclohexanol, first set | -10.01 | -10.14 | -8.23 | -8.38 |
| 2-Butanol | -0.42 | -0.29 | +1.33 | +1.38 |
| Pentane | -3.69 | -3.73 | -3.22 | -3.19 |
| Toluene (left out) | -3.39 | -4.16 | -2.42 | -3.33 |
| Methyl propanoate (left out) | -6.65 | -6.06 | -5.13 | -5.08 |

Most of these clusters were in the training, except for the last two rows. On test clusters both networks are equally
close to their own labels (24.6 and 24.8 meV/A on atoms, 12.9 and 13.1 on whole molecules), and equally good on SPICE
and on CCSD(T) dimers as a whole. Contacts of 2-butanol and 2-propanol went from 3 % too strong to within 1 % of
CCSD(T); benzene contacts, already too weak, went from 12 to 15 % too weak.

**All three liquids improve.** Two runs of 20 ps each per liquid and network (same start box, different random numbers),
one gas run; density from the last 10 ps, Hvap from the last 15 ps. Mean, and the two runs:

| | Experiment | Labels as computed | Labels corrected |
|---|---|---|---|
| Benzene, density | 0.874 | 0.926 (+6 %): 0.935, 0.916 | 0.911 (+4 %): 0.910, 0.912 |
| Benzene, Hvap | 33.9 | 37.2 (+10 %): 37.7, 36.6 | 35.4 (+4 %): 35.5, 35.3 |
| Butyl acetate, density | 0.876 | 0.967 (+10 %): 0.963, 0.970 | 0.938 (+7 %): 0.942, 0.934 |
| Butyl acetate, Hvap | 43.9 | 54.6 (+24 %): 55.1, 54.1 | 50.9 (+16 %): 51.3, 50.4 |
| Methanol, density | 0.787 | 0.859 (+9 %): 0.855, 0.862 | 0.834 (+6 %): 0.834, 0.833 |
| Methanol, Hvap | 37.6 | 42.3 (+12 %): 42.2, 42.3 | 41.5 (+10 %): 41.3, 41.6 |

- In every case both runs with corrected labels lie below both runs with the original ones. The density falls by about
  0.015 to 0.03 g/mL and Hvap by about 1 to 4 kJ/mol. For the density of benzene the difference (0.015) is no larger than
  the spread between the two runs with original labels (0.019).
- **All values remain too high**, so superposition error is one cause of the excess and not the only one.
- Butyl acetate with corrected labels was still becoming denser at the end of both runs (0.947 in the last 5 ps).
- There are no methanol clusters in vacuum in the training; its change came through other molecules.

## Three-molecule energies corrected towards MP2

wB97M-V (def2-TZVP) binds three molecules more strongly than MP2 (aug-cc-pVDZ), both counterpoise corrected. A small
network learned the difference from 144 vacuum trimers, and its prediction was added to the cluster labels. The same
network fitted to 314 trimers reproduces left-out ones with an error of 0.010 kcal/mol (0.013 if a whole liquid is left
out); the difference itself is 0.042. The cluster labels would change by less than 0.1 kJ/mol per molecule. Two networks
were trained on corrected labels:

- **B:** as the network above (A), with corrected cluster labels.
- **C:** the same labels, and trained directly on MP2 three-molecule energies and forces of 275 trimers (`--trimers`).

| Errors of the three-molecule part on 29 trimers not trained on | A | B | C | C, its training trimers |
|---|---|---|---|---|
| Energy, rms (mean), kcal/mol | 0.049 (+0.009) | 0.067 (+0.040) | 0.052 (+0.002) | 0.009 (0.000) |
| Force on whole molecules, kcal/mol/A | 0.094 | 0.101 | 0.065 | 0.011 |

Liquids, all with three-body dispersion in MD ([DISPERSION.md](DISPERSION.md)); one run of 20 ps each, density from the
last 10 ps. Rough numbers.

| | Experiment | A | B | C |
|---|---|---|---|---|
| Benzene, density / Hvap | 0.874 / 33.9 | 0.859 / 31.5 | 0.786 / 27.4 | 0.788 / 26.9 |
| Butyl acetate | 0.876 / 43.9 | 0.907 / 47.1 | 0.841 / 43.1 | 0.848 / 42.0 |
| Methanol | 0.787 / 37.6 | 0.760 / 39.4 | 0.712 / 38.1 | 0.764 / 39.5 |

- **The correction did not improve the liquids as a whole.** C is as good as A or slightly better for butyl acetate and
  methanol, and clearly worse for benzene, which is now 10 % too light and 21 % under-bound.
- The average three-molecule energy of A, trained on uncorrected labels, was already close to MP2. The corrected labels
  pushed B past it; the trimers brought C back.
- C has weaker pairs: for benzene contacts 0.77 of CCSD(T), against 0.85 in A and 0.82 in B. The labels contain part of
  this error: wB97M-V itself gives 0.91 for 12 benzene pairs in def2-TZVP, and 0.97 to 1.03 for the other molecules tested.
- C reproduces its training trimers much better than others, so more trimers are needed.

## Labels corrected to CCSD(T) for pairs and MP2 for groups of three

Two networks followed, both trained directly on groups of three as well. **D** has the benzene pairs in its cluster
labels corrected to CCSD(T) (decision 42) and more trimers. **E** continues from D with

- cluster labels in which all pairs are corrected to CCSD(T) and all groups of three to MP2 (decisions 40 and 46),
- 941 training trimers, and 28 pairs with our own CCSD(T) energies and forces (`--pairs`, decisions 43 to 45).

Pairs taken from liquid snapshots (DES370K) against CCSD(T)/CBS. Binding: energy of the contact pairs relative to
CCSD(T). No network was trained on these pairs directly. They are not fully independent, however: the network that corrects
the pairs in the cluster labels was fitted to some of them (102 of the 210 benzene pairs, up to 10 % for the other liquids).
Toluene is not from a liquid: its pairs are one distance scan of one stacked arrangement, and 24 of its 25 were in that fit.
Without the pairs of the fit, the errors of D and E are 0.129 and 0.064 kcal/mol for benzene (40 pairs) and 0.154 and 0.103
for methanol (60 pairs).

| | Pairs | Binding, D | Binding, E | Error D, kcal/mol | Error E, kcal/mol |
|---|---|---|---|---|---|
| Benzene | 120 | 0.93 | 0.98 | 0.109 | 0.062 |
| n-Pentane | 88 | 0.93 | 0.97 | 0.097 | 0.055 |
| Acetone | 129 | 0.96 | 0.97 | 0.123 | 0.106 |
| Methyl acetate | 133 | 0.98 | 0.98 | 0.124 | 0.112 |
| Methanol | 82 | 1.03 | 1.01 | 0.146 | 0.099 |
| 2-Propanol | 156 | 0.98 | 1.00 | 0.112 | 0.104 |
| Methyl propanoate | 113 | 0.97 | 0.98 | 0.126 | 0.113 |
| Toluene | 20 | 1.04 | 1.07 | 0.162 | 0.226 |

Liquids with three-body dispersion in MD, one run each, averages over 15 ps. Density in g/mL, Hvap in kJ/mol. No
experimental value is used in the fitting.

| | Experiment | D | E |
|---|---|---|---|
| Benzene, density / Hvap | 0.874 / 33.9 | 0.841 / 30.3 | 0.874 / 33.0 |
| Methanol | 0.787 / 37.6 | 0.757 / 39.5 | 0.782 / 39.0 |
| Butyl acetate | 0.876 / 43.9 | 0.862 / 43.1 | 0.878 / 44.6 |

- **All three densities are within 1 % of experiment and the heats of vaporization within 4 %.** The runs are short:
  expect about 0.01 g/mL and 1 kJ/mol of noise. Butyl acetate in E uses two gas runs, which give 45.4 and 43.9 kJ/mol.
- Three liquids are a small test, and clusters of benzene and butyl acetate are in the training data. Liquids of
  molecules that are in no training set have not been simulated.
- The forces inside single molecules got worse, 83 against 72 meV/A on SPICE, because fewer SPICE atoms fit in a step.
- Toluene got worse, but this is one stacked arrangement at 20 distances and says little about the liquid.
- The 28 own pairs are memorized: 0.006 kcal/mol error on them, 0.119 on 13 pairs calculated later (D: 0.141, wB97M-V
  itself: 0.118). More pairs with a smaller weight are needed.
- E also learned from 2,783 published CCSD(T) distance scans of pairs of our own molecules, which D did not.
