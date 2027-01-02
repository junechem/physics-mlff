# physmlff

A machine-learned force field for molecular liquids in which the long-range physics is explicit, and each
part of it is fitted to quantum-chemical data that isolates that part.

**Status: early development.** All parts have a first trained version, tested on molecules left out of the fit:

- **Dispersion:** the mean energy of each of 18 small molecules is within 7 % of SAPT(DFT), for separated and for
  contact pairs ([docs/DISPERSION.md](docs/DISPERSION.md)).
- **Charges and induction:** the error of the dipoles of liquid clusters drops from 1.2 to 0.6 D in vacuum and from
  2.4 to 0.7 D inside external charges once neighbours polarize each other. The induction energy of separated
  pairs averages 1.08 of SAPT(DFT); pairs in contact are not described yet ([docs/CHARGES.md](docs/CHARGES.md)).
- **Short-range network:** one for all molecules, trained on SPICE 2, on clusters and groups of three corrected to MP2,
  and on CCSD(T) pairs. Contact pairs from liquids bind with 0.97 to 1.07 of CCSD(T); the network was not trained on
  them directly, but some were used to correct its labels ([docs/SHORT_RANGE.md](docs/SHORT_RANGE.md)).
- **Liquids:** density within 1 % and heat of vaporization within 4 % of experiment for benzene, methanol and butyl
  acetate, without any experimental value in the fitting. These are single runs, averaged over 15 ps, and only three
  liquids; molecules that are in no training set have not been simulated yet.

Problems found so far, several of them in the labels of the newest network: [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md).

## Why

Most machine-learned potentials see only a few angstroms around each atom. Adding electrostatics helps, but
the charges are usually inferred from total energies and forces, where the long-range signal is tiny, and
long-range dispersion is often left out. Bulk density does not reveal the problem, because errors cancel.

A pilot study on two liquids showed this directly ([docs/PILOT.md](docs/PILOT.md)). A published model with
latent charges and no explicit dispersion gave benzene's density to within about 4 %, while missing 23 % of
its heat of vaporization and essentially all of the binding between separated molecules.

## Idea

    E = E_short-range + E_Coulomb + E_polarization + E_dispersion

| Term | Form | Fitted to |
|---|---|---|
| Coulomb | charges from one learned increment per bond, between molecules only | gas-phase dipoles and quadrupoles |
| Polarization | charge moved along bonds and atomic dipoles, as the response to the field of the neighbours | dimer dipoles, SAPT induction |
| Dispersion | damped C6 and C8 from one learned volume ratio per atom | SAPT dispersion energies |
| Short range | equivariant message-passing network (MACE) | what remains of the DFT energies and forces |

- **No atom types.** Charges and C6 coefficients are continuous functions of an atom's surroundings.
- **Exactly neutral molecules.** Increments only move charge along bonds.
- **No double counting.** The physical terms are fitted first, frozen, and subtracted from the reference
  data before the network is trained.

The full design, with its known limits, is in [docs/DESIGN.md](docs/DESIGN.md).

## Layout

| Path | Contents |
|---|---|
| `src/physmlff/terms.py` | Coulomb, polarization and dispersion energies in differentiable PyTorch |
| `src/physmlff/networks.py`, `volumes.py`, `charges.py`, `induction.py` | the networks behind dispersion, bond increments and induction |
| `src/physmlff/longrange.py`, `periodic.py` | all explicit terms and their forces, for clusters (with optional external charges) and for periodic boxes |
| `src/physmlff/shortrange.py`, `dimers.py` | the MACE network, and CCSD(T) dimers as training data |
| `src/physmlff/topology.py` | bonds and molecules from geometry |
| `scripts/` | import of reference data, training of every part, molecular dynamics, checks, GPU job queue |
| `tests/` | neutrality, limits, reference values, forces against finite differences |
| `docs/` | [design](docs/DESIGN.md), [data](docs/DATA.md), [dispersion results](docs/DISPERSION.md), [charge results](docs/CHARGES.md), [short-range results](docs/SHORT_RANGE.md), [pilot study](docs/PILOT.md), [roadmap](docs/ROADMAP.md), [decisions](docs/DECISIONS.md), [known issues](docs/KNOWN_ISSUES.md) |

## Getting started

The environment is managed with [pixi](https://pixi.sh) and needs Linux with an NVIDIA GPU for training.

    pixi install
    pixi run test
    pixi run lint

Reference data are not part of the repository; [docs/DATA.md](docs/DATA.md) says where each set comes from.

## License

The code is released under the [MIT License](LICENSE). Reference data and pretrained weights are not included and
keep their own licences, listed in [docs/DATA.md](docs/DATA.md).
