# Decisions

| # | Decision | Reason |
|---|---|---|
| 1 | Fit each long-range term to data that isolates it, freeze it, then train the network on the remainder | total energies and forces cannot separate the terms; adding dispersion to a finished model double counts |
| 2 | No atom types | assignments are ambiguous; the network's features already describe the surroundings continuously |
| 3 | Charges from bond increments rather than per atom | exact neutrality, dipole linear in the unknowns, natural place for the polarization cost |
| 4 | Induced charges from the network, not from a self-consistent field | simple and fast, no convergence error; the price is finite reach |
| 5 | Never fit to atomic charges from a density partition | they are not unique; dipoles, quadrupoles and energies are |
| 6 | C6 from a learned volume ratio, trained on SAPT dispersion | one number per atom sets strength and damping; the data decide how carbon and hydrogen share it |
| 7 | One global SAPT0 to SAPT(DFT) scale instead of one per molecule (replaced by 15) | transferable |
| 8 | Geometric-mean C6 | allows Ewald summation, needed for interfaces |
| 9 | Coulomb and dispersion only between different molecules | the network covers the inside of a molecule |
| 10 | Fully flexible molecules and a 1 fs time step in MD | constraints would remove information the model is trained on |
| 11 | Judge liquids by density and heat of vaporization together | density alone hid a 23 % error in the pilot |
| 12 | Step 5 starts with the 343 vacuum clusters | the other 393 include an external field |
| 13 | Dispersion is C6 + C8, with C8 from the D3 recipe and no strength of its own | C6 alone missed either separated or contact pairs; a fitted C8 strength did not do better on SAPT(DFT) |
| 14 | Splinter level: aug-cc-pV(D+d)Z, exchange-dispersion not scaled | the smaller basis gives about 20 % less dispersion; the scaling is an empirical addition that matters only at very short range |
| 15 | SAPT0 to SAPT(DFT) by one number per element, added to ln v (replaces 7) | SAPT0 over-estimates aromatic dispersion by about 20 % relative to other molecules; checked on left-out molecules |
| 16 | The penalty on v pulls towards a fitted value per element, not towards 1 | the free atom is a poor guess for a bonded one; where data say nothing, the element's average is better |
| 17 | Dimers above +5 kcal/mol in total are left out of the dispersion fit | they are not visited in a liquid |
| 18 | The molecules of our own SAPT(DFT) set are held out of the Splinter fit | keeps that set an independent test |
| 19 | Induced increments follow from the field of the neighbours (one compliance per bond), not from a network that sees the neighbours | the network gave a third of the separated induction energy and larger cluster dipole errors ([CHARGES.md](CHARGES.md)) |
| 20 | Atomic dipoles are in the first version | without them separated benzene pairs get half of their induction energy |
| 21 | Gas-phase and induced parts are fitted together, on total dipoles of single molecules and dimers | SPICE has no dipoles of the monomers at the dimer geometries, and the gas-phase error is as large as many induced dipoles |
| 22 | Induction energies enter the fit only above 0.9 of the van der Waals contact distance | closer in they contain charge transfer, which is left to the short-range network |
| 23 | External point charges act on the charges, bonds and atoms like neighbours that do not respond | makes the 393 clusters in external charges usable without new QM |
| 24 | One short-range network for all molecules, not one per liquid | the goal is a transferable model; molecules left out of the training are described nearly as well |
| 25 | Forces of molecules within 2.5 A of an external charge, and energies of clusters with such molecules, are not used | their net force errors stay above 100 meV/A; smeared charges cannot describe the contact |
| 26 | Charges and dipoles in a periodic box: reciprocal sum only, conducting boundary | charges smeared over 1 A make the sum converge without a real-space part |
| 27 | Dispersion in a periodic box: r^-6 by Ewald sum, r^-8 beyond 10 A by its average | no assumption of a uniform liquid for the part that matters at a surface |
| 28 | Contact energies are judged against CCSD(T) (DES370K), not against our SAPT(DFT) dimers | judged through the model, our SAPT(DFT) contact energies are weaker than CCSD(T) by 10 to 20 % for most molecules |
| 29 | The short-range network is also trained on CCSD(T) dimer energies (DES370K), without our own molecules | halves the excess of hydrogen bonds on unseen molecules at almost no cost in cluster forces |
| 30 | **Clusters computed inside external point charges are never used in training.** This withdraws 23 and 25 as far as training is concerned and returns to 12; the training scripts skip these files | errors in describing the point charges would be learned as interactions between molecules |
| 31 | The short-range network is trained on SPICE 2, the vacuum clusters and CCSD(T) dimers at the same time, each with its own share of every step | the design asked for SPICE from the start; the small sets must not be drowned by the large one |
| 32 | The short-range network can have a second output head for the vacuum clusters; the main head (SPICE and CCSD(T)) is the one used in MD. One head is kept unless two are clearly better on held-out clusters and on SPICE | the clusters are at another level of theory than SPICE; whether this matters is being tested with both variants trained on the same data |
| 33 | One output head. The two-head option stays in the code but is not used | two heads were only 4 to 12 % better on their own data, and the head used in MD was about 20 % worse on net forces in clusters |
| 34 | Superposition error is removed from the energies and forces of the vacuum clusters before training: counterpoise correction of every molecule in the basis of its whole cluster, both calculations fully converged | it is an inward pull between molecules that a flexible network would learn as real; sums over pairs overestimate it by 45 % |
| 35 | The correction is computed with an own program instead of ORCA | about 80 times less computing time for the same molecule, and closer to exact PySCF references than ORCA in the one case where both were compared |
| 36 | The short-range network is trained on the cluster labels without superposition error | same training otherwise: the network learns the weaker inward pull, density and heat of vaporization of all three test liquids move towards experiment, and errors on SPICE and CCSD(T) dimers do not grow as a whole |
| 37 | SPICE is not corrected for superposition error | in its larger basis the error between polar molecules is a sixth to a third of ours; between nonpolar molecules it is nearly as large, but the network still reproduces the pull of the corrected clusters |
| 38 | MD runs save the positions of all atoms every picosecond, molecules not moved back into the box | structure, hydrogen bonds and diffusion can be analysed afterwards; about 60 kB per frame for 1,000 atoms |
| 39 | Three-body dispersion between three different molecules is added in MD, never in training | the density functional behind the labels does not contain it; without any fit it matches CCSD(T) minus MP2 on 69 trimers, see DISPERSION.md |
| 40 | Energies and forces of three molecules are learned separately: a small network is fitted to MP2 minus wB97M-V for vacuum trimers, and its prediction is added to the cluster labels | wB97M-V (def2-TZVP, counterpoise corrected) binds three molecules too strongly compared with MP2 (aug-cc-pVDZ, counterpoise corrected); whole clusters are too large for the better method. Three-body dispersion is in neither method and stays in MD only (39) |
| 41 | The short-range network can also be trained directly on three-molecule energies and forces of trimers | cluster energies fix only the sum of pairs and groups of three, and a network can get the sum right with errors in both. First result: on 29 trimers not trained on, the average energy is right and net forces on molecules are 31 % better than without this training, but the error of single energies is not smaller (0.052 against 0.009 kcal/mol on training trimers), so 275 trimers are too few |
| 42 | Benzene pairs in the cluster labels are corrected from wB97M-V to CCSD(T)/CBS (DES370K), energies and forces, by a fitted sum over atom pairs of smooth functions of the distance | in def2-TZVP with counterpoise wB97M-V gives only 86 % of the CCSD(T) binding over 220 benzene pairs in all orientations. Whole scans and snapshots left out: energy error 0.19 to 0.03 kcal/mol, slopes along scans 0.21 to 0.09 kcal/mol/A. The reference has no forces, so the division of the force between the atoms of a molecule is not checked. Other molecules are within 3 % and are not corrected |
