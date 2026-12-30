# Dispersion term: results

Training step 3 of [DESIGN.md](DESIGN.md), December 2026. A small network gives every atom a volume ratio v from
the geometry of its own molecule. It is fitted to SAPT0 dispersion energies of Splinter dimers and then
carried over to SAPT(DFT) with four numbers, one per element.

    scripts/import_splinter.py data/raw/splinter data/splinter_chno.npz
    scripts/train_dispersion.py runs/dispersion/network_c8_1 --steps 3000
    scripts/calibrate_dispersion.py runs/dispersion/network_c8_1

Training takes about two minutes on an RTX 2070 SUPER.

**Data.** 601,974 neutral H, C, N, O dimers of 239 molecules, SAPT0/aug-cc-pV(D+d)Z. Dimers with a total
interaction above +5 kcal/mol are left out. 40 molecules are held out for testing and 19 for validation; a
training dimer contains neither. Benzene, toluene, acetic acid and methanol are always held out, because they
are also in the SAPT(DFT) set.

In the tables, "ratio" is the sum of the model energies over the sum of the reference energies and "error" is the
relative root-mean-square error of single dimers. Separated means less than 0.1 kcal/mol of exchange and contact
at least 1 kcal/mol for Splinter; the SAPT(DFT) set has its own labels.

## Unseen molecules, SAPT0

| Model | Separated: ratio, error | Contact: ratio, error |
|---|---|---|
| One v per element, C6 | 1.07, 12 % | 0.98, 8 % |
| One v per element, C6 + C8 | 1.00, 8 % | 1.02, 9 % |
| Network, C6 | 1.05, 7 % | 0.99, 4 % |
| **Network, C6 + C8** | **0.99, 4 %** | **1.01, 6 %** |
| Network, C6 + C8 of free strength (0.54) | 1.01, 4 % | 1.01, 4 % |

With the network, every held-out molecule is within 10 % of SAPT0 on average, separated and in contact.

## Unseen molecules, SAPT(DFT)

570 dimers of 18 molecules, 20 separated and 10 in contact for each of 19 sets. The numbers are for molecules
left out of the correction, one at a time.

| Model | Correction | Separated: ratio, error | Contact: ratio, error | Worst molecule |
|---|---|---|---|---|
| Network, C6 + C8 | one global scale | 1.05, 10 % | 1.00, 10 % | benzene, about 1.2 for both |
| Network, C6 | per element | 1.08, 12 % | 1.00, 4 % | 2-butanol, 1.12 separated |
| **Network, C6 + C8** | **per element** | **0.98, 5 %** | **1.01, 5 %** | N-methylformamide, 0.93 separated |
| Network, C6 + C8 of free strength | per element | 1.02, 6 % | 1.01, 4 % | 2-butanol, 1.06 separated |

Leaving out a whole family at a time (aromatics, alcohols, esters, ketones, amides) is harder: the ratios stay
between about 0.88 (separated benzene) and 1.11 (N-methylformamide in contact).

## What it shows

1. **C6 alone cannot describe separated and contact pairs together.** Adding C8 with the standard D3 recipe, and no
   new parameter, removes the gap that the design named as a known limit.
2. **One global scale from SAPT0 to SAPT(DFT) is not enough.** SAPT0 gives aromatic molecules about 20 % too much
   dispersion relative to the others, at every distance, so the error is in the reference level and not in the
   form. One number per element corrects it.
3. **Hydrogen carries more than fixed volume ratios suggest.** In n-pentane v is 0.68 for carbon and 0.65 for
   hydrogen, and pairs with at least one hydrogen make up 81 % of the dispersion. In benzene v is 0.79 and 0.60,
   close to the Tkatchenko-Scheffler ratios (0.81 and 0.61).

## Limits

- The correction rests on 18 small molecules without heteroaromatic rings, and nitrogen only occurs in amides.
- How the total is divided between carbon and hydrogen is only as certain as the energies make it. Different
  splits fit almost equally well.
- Only H, C, N and O. A cluster check in periodic liquids has not been done.
- An earlier version of the network was discontinuous at its 5 A cutoff. A test caught it, and all numbers here are
  from the corrected version.
