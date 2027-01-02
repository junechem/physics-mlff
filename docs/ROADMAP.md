# Roadmap

| | Step | Done when |
|---|---|---|
| done | Design, data import, long-range terms for clusters, tests | |
| done | Splinter reader, with splits **by molecule** | number of dimers matches the published one |
| done | Step 3: dispersion ([results](DISPERSION.md)) | unseen molecules within 10 % of SAPT dispersion, contact and separated |
| done | SPICE 2 reader (neutral C, H, N, O), with splits by molecule | units checked, origin of the quadrupole checked |
| done | Step 1: gas-phase increments ([results](CHARGES.md)) | dipoles and quadrupoles of unseen molecules |
| done | Step 2: induced charges and atomic dipoles, and their cost ([results](CHARGES.md)) | induced dipoles of unseen dimers and of the liquid clusters |
| done | Interaction with external point charges, for checks of the dipoles only; such clusters are never used in training | dipoles of the 393 clusters in external charges |
| next | Step 5: short-range network ([results](SHORT_RANGE.md)) | trained on SPICE 2 as well: done; lower molecular force error than the pilot on the same test clusters: not yet; hydrogen bonds against CCSD(T) |
| done | Periodic sums and an OpenMM driver | matches the cluster code, conserves energy |
| next | Liquids: density and heat of vaporization ([first results](SHORT_RANGE.md#first-liquids)) | three liquids within 1 % in density and 4 % in heat of vaporization: done in short runs; longer runs and liquids of molecules never trained on: not yet |
| | Surface tension, OMol25 basis-set check | |

Dispersion came first because its target is the cleanest and needs no other part of the model.
