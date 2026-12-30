# physmlff

A machine-learned force field for molecular liquids in which the long-range physics is explicit, and each
part of it is fitted to quantum-chemical data that isolates that part.

**Status: early development.** The first part, dispersion, is trained. For each of 18 small molecules left out of the
fit, its mean dispersion energy is within 7 % of SAPT(DFT), for separated and for contact pairs
([docs/DISPERSION.md](docs/DISPERSION.md)). Charges and the short-range network come next. No liquid has been
simulated with this model yet.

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
| Polarization | an induced part of each increment, with a quadratic cost | dimer and cluster dipoles, SAPT induction |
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
| `src/physmlff/networks.py`, `volumes.py`, `charges.py` | the networks behind the dispersion term and the bond increments |
| `src/physmlff/topology.py` | bonds and molecules from geometry |
| `scripts/` | import of reference data, training and calibration of the dispersion term, GPU job queue |
| `tests/` | neutrality, limits, reference values, forces against finite differences |
| `docs/` | [design](docs/DESIGN.md), [data](docs/DATA.md), [dispersion results](docs/DISPERSION.md), [pilot study](docs/PILOT.md), [roadmap](docs/ROADMAP.md), [decisions](docs/DECISIONS.md) |

## Getting started

The environment is managed with [pixi](https://pixi.sh) and needs Linux with an NVIDIA GPU for training.

    pixi install
    pixi run test
    pixi run lint

Reference data are not part of the repository; [docs/DATA.md](docs/DATA.md) says where each set comes from.

## License

The code is released under the [MIT License](LICENSE). Reference data and pretrained weights are not included and
keep their own licences, listed in [docs/DATA.md](docs/DATA.md).
