# Pilot study

The public MACELES-OFF (small) model was fine-tuned separately for benzene and butyl acetate, each on 32 of
its own liquid clusters (wB97M-V/def2-TZVP; 4 more for validation, 4 for testing), and used in short liquid
simulations.

**These are rough numbers.** Each is a single run of 10 to 20 ps in a small box, averaged after 5 ps, and some
densities were still drifting. The experimental values used for comparison
are benzene 0.874 g/mL and 33.8 kJ/mol, butyl acetate 0.876 g/mL and 43.9 kJ/mol. The heats of vaporization agree with
the averages of the [NIST WebBook](https://webbook.nist.gov) (33.9 +- 0.1 and 43 +- 4 kJ/mol); the densities still
need to be checked against a primary source.

## Models

- **Published:** MACELES-OFF as released. Latent charges, no explicit long-range dispersion.
- **Fine-tuned, no dispersion:** the same architecture, trained on the unmodified cluster data.
- **Fine-tuned, with dispersion:** a C6 tail, scaled per molecule to SAPT(DFT), subtracted before training and
  added back in MD. It reaches full strength at the network's cutoff, 4.5 A.

## Results

Net force on whole molecules on test clusters, and dimer interaction energies relative to SAPT(DFT):

| | Molecular force error (meV/A) | Contact pairs, model / SAPT | Separated pairs, model / SAPT |
|---|---|---|---|
| **Benzene** | | | |
| Published | 25.1 | 0.81 | 0.00 |
| Fine-tuned, no dispersion | 12.9 | 0.58 | -0.05 |
| Fine-tuned, with dispersion | 9.2 | 0.97 | 1.05 |
| **Butyl acetate** | | | |
| Published | 20.0 | 0.90 | -0.03 |
| Fine-tuned, no dispersion | 15.1 | 0.86 | -0.07 |
| Fine-tuned, with dispersion | 12.5 | 1.13 | 0.78 |

Liquids, relative to experiment:

| | Benzene density | Benzene Hvap | Butyl acetate density | Butyl acetate Hvap |
|---|---|---|---|---|
| Published | +3.5 % | -23 % | +2 % | -18 % |
| Fine-tuned, no dispersion | -5 % | -44 % | 0 % | -23 % |
| Fine-tuned, with dispersion | +7.5 % | +11 % | +12 % | +18 % |

## What it taught

1. **Density alone misleads.** The published model's densities look good while about a fifth of the cohesive
   energy is missing. Butyl acetate without dispersion even matches the experimental density, with 23 % too
   little heat of vaporization.
2. **Explicit dispersion is necessary.** Without it the network cannot represent separated pairs, however it is
   trained.
3. **It is not sufficient.** With it, both liquids are too dense and too strongly bound. These models reproduce
   the net inward pull between molecules in the QM clusters to within 0.3 kJ/mol per molecule, so the excess
   may come from the QM level or from arrangements the clusters do not sample. This is unresolved.
4. **Low force errors do not guarantee a good liquid.** The molecular force error of the fine-tuned models is
   less than half that of classical force fields fitted to the same data, and the classical liquids are better.
5. **Terms cannot be switched on atom pair by atom pair for charges.** That cuts neutral molecules apart and
   produced false forces of over 1000 meV/A. Smearing the charges avoids it.
