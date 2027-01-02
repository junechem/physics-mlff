# Known issues

State of 2027-01-02. Network E is the newest one in [SHORT_RANGE.md](SHORT_RANGE.md). The numbers of decisions refer to
[DECISIONS.md](DECISIONS.md). No new network is trained before issues 1 to 8 and 12 have a solution.

## Labels

| # | Issue | Evidence | State |
|---|---|---|---|
| 1 | The step CCSD(T) minus MP2 was done in aug-cc-pVDZ for hydrogen-bonded pairs as well, which binds them too weakly. 14 finished pairs of methanol, acetic acid, N-methylformamide and 2-propanol are affected; most of them were used for E | strongly bound methanol pair: 0.076 kcal/mol in double zeta, 0.010 in triple zeta, 0.011 published. Published benchmark (S22): mean error of double zeta 0.18 kcal/mol for hydrogen bonds, 0.05 for dispersion. A second methanol pair: 0.173 in double zeta, 0.060 in triple zeta | all methanol pairs and the hydrogen-bonded acetic acid pairs are calculated in triple zeta; the program is checked (energy, and forces against numerical ones) |
| 2 | 36 hydrogen-bonded pairs of N-methylformamide, 2-propanol and 2-butanol do not fit on an 8 GB card in triple zeta | memory estimate 8 to 28 GB | on hold, no solution yet |
| 3 | The pair correction of the cluster labels (46) was applied to molecules for which it had no data: butyl acetate, cumene, cyclohexanol and 1-butanol, 142 of the 263 clusters | count | open |
| 4 | The pair correction carries over poorly to molecules it has not seen | table below | open; it has learned from 14 molecules only, and most of its published pairs contain benzene |
| 5 | The correction for groups of three (40) has the same gap: two trimers each of butyl acetate and cyclohexanol, none of cumene and 1-butanol | count | open. Its basis set is sufficient: 0.012 kcal/mol from the basis set limit on 12 trimers |
| 6 | The pairs calculated with CCSD(T) and the clusters are mostly of different molecules | count | open |
| 12 | The published CCSD(T) energies (DES370K) have issue 1 as well. Their step CCSD(T) minus MP2 is in aug-cc-pVTZ for small molecules, in a reduced triple zeta for medium ones, and in aug-cc-pVDZ for larger ones, among them 1-propanol, 2-propanol, 2-butanol, cyclopentanol, propionic acid and N-methylacetamide | hydrogen-bonded pairs with a double zeta step: 846 of the 12,000 training pairs of other molecules (all networks since decision 29), 166 of the distance scans and 8 of the 480 pairs behind the correction (E) | these pairs will be left out; enough hydrogen-bonded pairs with triple zeta remain |

## Tests

| # | Issue | State |
|---|---|---|
| 7 | The test behind decision 46 left out only our own pairs of a liquid. Published pairs of the same molecule stayed in the fit, except for butanone, N-methylformamide and acetic acid | repeated correctly, see below |
| 8 | Toluene and methyl propanoate are meant to be unseen, but the pair correction was fitted to 61 published pairs with toluene and 21 of methyl propanoate. The network itself was not trained on them | to be removed from the fit before the next training |
| 9 | There is little to judge by: 13 held-back pairs of our own, one training per network, 20 ps per liquid. The 28 pairs in the training are memorized | open |
| 10 | Several things changed at once between D and E, so the cause of the improvement is not known | a training without the published distance scans is being tested |
| 11 | The heat of vaporization of methanol is 1.4 kJ/mol too high with E, for an unknown reason | open |

## Pair correction on molecules it has not seen

Each row is a fit without any pair, ours or published, that contains the molecule. Root mean square error in kcal/mol
against CCSD(T) minus wB97M-V; "before" is wB97M-V itself.

| Left out | Pairs | Before | After |
|---|---|---|---|
| Benzene | 314 published | 0.185 | 0.091 |
| Toluene | 61 published | 0.109 | 0.103 |
| n-Pentane | 47 published | 0.091 | 0.075 |
| 2-Propanol | 22 published | 0.092 | 0.078 |
| Methanol | 21 published | 0.121 | 0.116 |
| Methyl propanoate | 21 published | 0.139 | 0.131 |
| Acetone | 23 published | 0.101 | 0.030 |
| Methyl acetate | 21 published | 0.073 | 0.039 |
| N,N-Dimethylformamide | 3 ours | 0.155 | 0.081 |
| N-Methylformamide | 4 ours | 0.217 | 0.088 |
| Butanone | 3 ours | 0.037 | 0.034 |
| 2-Butanol | 2 ours | 0.064 | 0.124 |
| Acetic acid | 5 ours | 0.197 | 0.634 |

Our own pairs of alcohols, acids and amides still contain the error of issue 1. The net force on a whole molecule
improves for some molecules and gets worse for 2-propanol, methanol, N,N-dimethylformamide and acetic acid.
