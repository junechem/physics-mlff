# Roadmap

| | Step | Done when |
|---|---|---|
| done | Design, data import, long-range terms for clusters, tests | |
| done | Splinter reader, with splits **by molecule** | number of dimers matches the published one |
| done | Step 3: dispersion ([results](DISPERSION.md)) | unseen molecules within 10 % of SAPT dispersion, contact and separated |
| next | SPICE 2 reader (neutral C, H, N, O), with splits by molecule | counts and units checked against the paper |
| | Step 1: gas-phase increments | dipoles and quadrupoles of unseen molecules |
| | Step 2: induced increments and their cost | induced dipoles of unseen dimers and of the liquid clusters |
| | Step 5: short-range network | lower molecular force error than the pilot on the same test clusters |
| | Periodic Ewald sums and an OpenMM driver | matches the cluster code, conserves energy |
| | Liquids: density and heat of vaporization | |
| | Interaction with external point charges | makes the other 393 clusters usable |
| | Atomic dipoles, surface tension, OMol25 basis-set check | |

Dispersion came first because its target is the cleanest and needs no other part of the model.
