# Can three racetracks share one measured channel on another chip?

[Chrostowski et al.](https://doi.org/10.1364/OFC.2014.Th2A.37) studied 371 nominally identical resonators. Using the MIT-licensed [IME A1 archive](https://github.com/lukasc-ubc/SiP-variability/tree/b96e26205358fef3215b9ea7316120d2fc388595/datasets), we tested the [earlier A4 channel rule](wafer-mat01.md) on two coordinate-matched runs. The archive describes chip10 as the likely source for that paper. Its 371 x,y labels match the explicit coordinate table for the 13 October 2013 data in folder 19. The first holdout candidate, chip13, has 369 IDs without a verified coordinate map for that run. We preserved that [mismatch](chip-mat01-source.json) and left its spectra unscored.

For each pilot, select two other devices on chip10 sharing the pilot's dip within 0.30 nm. Ties minimise layout diameter. Keep all 371 pilots, including failures. The [protocol](chip-mat01-plan.json) tests every detector because the through port and power units are ambiguous. Treating readings as linear watts fails positivity on every device. The following counts assume logarithmic readings in dBm. Each triplet requires both targets. Raw and smoothed tests use separate pilot dip choices.

| Measurement | Available pilots | Raw | Smoothed | Both | Layout alone, both | Fixed 1550 nm, both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| chip10 column 1 | 259 | 12 | 9 | 9 | 13 | 8 |
| chip10 column 2 | 274 | 275 | 275 | 274 | 32 | 156 |
| folder 19 detector 0 | 208 | 14 | 13 | 13 | 18 | 9 |
| detector 1 | 275 | 51 | 218 | 43 | 31 | 45 |
| detector 2 | 2 | 0 | 0 | 0 | 0 | 0 |
| detector 3 | 2 | 0 | 20 | 0 | 0 | 0 |

Selection by pilot availability favoured column 2. Yet 260 raw and 278 smoothed traces there have more than two dips in 10 nm. That conflicts with the paper's typical spacing near 7 nm for a single resonance family. On detector 1 the two methods accept different triplets in 183 cases. Detector 1 has more than two dips in 231 raw and 342 smoothed traces. Availability alone cannot identify a usable signal.

## Requiring adjacent orders

Before scoring folder 19 we froze both the [original choices](chip-mat01-train.json.gz) in `dd98e2f` and an [additional diagnostic](comb-mat01-plan.json) in `650c13b`. Require adjacent dips on each side, both 5.5–8.5 nm away, with the spacings agreeing within 0.30 nm. These are assumed limits. Column 1 alone retains qualifying pilot dips on chip10. Its 121 pilots yield 119 joint successes. Only detector 0 retains any in folder 19. Of 371 pilots, 85 qualify, 13 pass raw, 12 pass smoothed and **12 pass both**. Layout alone achieves 3 and fixed wavelength achieves 11. Thus the apparent advantage over fixed wavelength is one case here.

Taking disjoint selected triples greedily in pilot order gives 2/90, with a diagnostic two-sided 95% Wilson lower limit of 0.61% against 98%. These observations share fabrication and measurement conditions. None establishes wafer yield, resonance order or even the detector's physical connection.

## Replay

A separate local check read the matrices and matched scalar extrema and shoulder medians against all primary masks. Applying the spacing test to one continuous 32 nm trace instead of three overlapping spans reproduced the training digest and all reserved counts.

Keep the three ZIPs in directory `D` under their [published names](chip-mat01-source.json). Use one CPU, NumPy 2.4.6 and SciPy 1.17.1.

```sh
export PYTHONPATH=src:tests:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest test_chip_mat01 test_comb_mat01
p=docs/verification
python -m scripts.chip_mat01 "$D" train.gz
python -m scripts.chip_mat01 "$D" "$p/chip-mat01-train.json.gz" 7d8bc6554f5520b8d41dda25fdea752e9403a903972824aff3c848bc8665e0ed held.gz
python -m scripts.comb_mat01 "$D" adjacent.json
python -m scripts.comb_mat01 "$D" "$p/comb-mat01-train.json" reserved.json
```

[Held masks](chip-mat01-held.json.gz) use ID 1 in the high bit of byte one. [Training](comb-mat01-train.json) and [held](comb-mat01-held.json) recurrence counts list raw, smoothed, both and the disjoint subset for selected, layout and fixed policies. Each receipt lists logarithmic channels before linear. Layout and fixed subset counts reuse the selected pilots.
