# Which bulk silicon fit transfers to a 224 nm film?

On a 224 nm silicon-on-insulator (SOI) film, **neither bulk fit passes throughout 800–840 nm**. The Schinke fit had passed two [bulk transmission comparisons](transmission-si30.md) at 810 and 830 nm. Here it underestimates extinction at every shared wavelength. Jellison's fit passes extinction across the shared band, but misses the real index at 832.21 and 837.84 nm. Its original 17.14% held-out error still limits use to exploration.

## New specimen

[X. Wang et al.](https://doi.org/10.1063/5.0276240) studied thermoreflectance of silicon nanodisks. The [author-supplied CC0 table](https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/e6d15e364f70de1cad8a96a20f75689f2fba8b21/database/data/main/Si/nk/Wang-25C.yml) identifies ellipsometry of SOI on silica at 25 °C. We tested these processed optical constants, distinct from H. Wang's 2013 transmission measurements. No pointwise uncertainty is supplied. Thickness, processing, temperature, optical model and instrument effects remain confounded.

We [registered](soi-mat01-protocol.json) every target wavelength in each source band and froze the predictions before inspecting target constants. Require absolute errors ≤0.01 in real index n and ≤0.0005 in extinction k, and relative k error ≤15% above k = 0.0001.

| Source | Joint passes below 800 nm | 800–840 nm | Above 840 nm | Peak relative k error in shared band |
|---|---:|---:|---:|---:|
| Jellison fit | 3/12 | 6/8 | — | 9.21% |
| Jellison table | 5/12 | 3/8 | — | 17.13% |
| Schinke fit | — | 0/8 | 0/18 | 23.21% |
| Schinke table | — | 0/8 | 0/18 | 24.64% |

Dashes mark unsupported bands. Samples span 742.51–953.85 nm. Tables use linear interpolation in wavelength. At 810 and 830 nm, interpolation of the SOI data in either wavelength or photon energy gives 2/2 for the Jellison fit and 0/2 for the Schinke fit. The Jellison n error at 830 nm reaches 0.00993. Using the upper adjacent reading instead gives 0.01140. These two tests are sensitive to interpolation and lack exact SOI samples.

## Within this table

The application fitted 14 training rows from 742.51–837.84 nm. Fixed poles, refined poles and linear interpolation each passed all six reserved rows. Their maximum relative k errors were 1.345%, 0.325% and 0.049%. Replacing all withheld n,k pairs with dummy values left predictions unchanged. These tests measure interpolation within one processed series.

## Replay

Save the linked CC0 file as `Wang-25C.yml`. Use a fresh output path.

```sh
.venv/bin/python -m scripts.soi_mat01 Wang-25C.yml result.gz
.venv/bin/python -m unittest discover -s tests -p test_soi_mat01.py
```

The [receipt](soi-mat01.json.gz) stores error maxima in n, k, relative k order. Signs indicate passes and misses in ascending wavelength order. Independent forced oscillators agreed within 1e-12. A separate 60-digit audit confirmed all 142 point decisions. Initial strict band-type validation and an audit lookup in reciprocal units failed before completing. Native floats and wavelength-keyed lookup fixed those errors.
