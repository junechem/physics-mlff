# Decisions

| # | Decision | Reason |
|---|---|---|
| 1 | Fit each long-range term to data that isolates it, freeze it, then train the network on the remainder | total energies and forces cannot separate the terms; adding dispersion to a finished model double counts |
| 2 | No atom types | assignments are ambiguous; the network's features already describe the surroundings continuously |
| 3 | Charges from bond increments rather than per atom | exact neutrality, dipole linear in the unknowns, natural place for the polarization cost |
| 4 | Induced charges from the network, not from a self-consistent field | simple and fast, no convergence error; the price is finite reach |
| 5 | Never fit to atomic charges from a density partition | they are not unique; dipoles, quadrupoles and energies are |
| 6 | C6 from a learned volume ratio, trained on SAPT dispersion | one number per atom sets strength and damping; the data decide how carbon and hydrogen share it |
| 7 | One global SAPT0 to SAPT(DFT) scale instead of one per molecule | transferable |
| 8 | Geometric-mean C6 | allows Ewald summation, needed for interfaces |
| 9 | Coulomb and dispersion only between different molecules | the network covers the inside of a molecule |
| 10 | Fully flexible molecules and a 1 fs time step in MD | constraints would remove information the model is trained on |
| 11 | Judge liquids by density and heat of vaporization together | density alone hid a 23 % error in the pilot |
| 12 | Step 5 starts with the 343 vacuum clusters | the other 393 include an external field |
