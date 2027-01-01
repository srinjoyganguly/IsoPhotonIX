# Silicon dispersion between two temperatures

Can a model predict a small thermal change when it already predicts the optical constants? For [Wang et al.](https://doi.org/10.1063/5.0276240), the absolute predictions transfer much better than the changes. We used processed SOI ellipsometry on a 224 nm film. The [protocol](temperature-mat01-protocol.json) links the CC0 tables and pins all five files. The [frozen forecasts](../../scripts/temperature_mat01.py) in `9df9880` preceded retrieval of the 35, 45 and 55 °C tables. All temperatures belong to one published series.

## Absolute and differential checks

At both endpoints the installed continuous fit passed six reserved wavelengths. Blending the two passive permittivities preserves positive pole strengths and damping. A single fractional shift of the cold resonances reached the search boundary of +500 ppm/K. An additional control interpolates the complete tables.

| Prediction | Joint n,k out of 60 | n changes out of 80 | k changes | Reflectance changes |
|---|---:|---:|---:|---:|
| Fixed at 25 °C | 41 | 0 | 2 | 3 |
| Linear tables | 60 | 20 | 0 | 18 |
| Permittivity blend | 60 | 20 | 0 | 15 |
| Common shift | 60 | 7 | 2 | 13 |

The [scores](temperature-mat01.json.gz) use four consecutive 10 K intervals at 20 wavelengths. From 45 to 55 °C, k falls at 13 wavelengths. At **every** wavelength the span of the four slopes exceeds twice the respective absolute tolerance for each quantity. A constant slope therefore cannot satisfy all four tests. The data lack pointwise uncertainties. Reflectance here is derived for air, the film and a semi-infinite index of 1.45. These results do not establish a heating law or a measured device response.

## Where the film simulation disagrees

The native blocks missed the complex amplitude limits in all 100 finest-mesh cases. The [interface control](stagger-mat01-protocol.json) independently propagated the discrete electric field recurrence. Only profile 21 of 36 reproduced native raw complex amplitudes to 0.0001. Both faces average instantaneous permittivity but include full pole strengths. At aligned interfaces this adds one cell's integrated oscillator strength. Maximum disagreement with that profile was 6.14 × 10⁻⁸. A separate banded solve reproduced the profile errors within 2.83 × 10⁻¹⁴.

The [staggering receipt](stagger-mat01.json.gz) orders the native block first, then tangential cell averages at offsets of 0, ¼ and ½ cell. Columns give R, T, A, complex r and t, then r and t at Yee nodes. Each amplitude references the physical faces. Sampling changed t by at most 0.000213. All 1,500 averaged finest-mesh power and centred amplitude errors were below 0.002. All 240 reflectance secants passed against the same continuum model.

One aligned absorptance error **grew** at 25 °C and 810.46 nm, from −2.50 × 10⁻⁸ to +7.84 × 10⁻⁸. With the discrete transmitted power scaled by the ratio of the sines of the substrate and air phase steps, the infinite-lattice errors are −1.85 × 10⁻⁸ and +8.45 × 10⁻⁸. A local diagnostic extended the domain to ±4 µm, keeping the PML onset fixed with 2 µm absorbers. At 250, 500 and 1,000 cells/µm the errors were −1.08, +9.21 and +3.42 × 10⁻⁸. The failed refinement test persists without the original outer boundary.

## Replay

Place the five Wang files in a fresh directory `$D`. Use the project Python and `$M` for the registered serial Meep interpreter, one CPU core and no GPU. A point Yee monitor returned zero in a vacuum pilot. The staggered control samples the middle of three Yee nodes using a one-cell span.

```sh
export PYTHONPATH=src:. CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P=.venv/bin/python
F="$D/temperature-freeze.json"
"$P" -m scripts.temperature_mat01 "$D" "$F"
for r in 250 500
do
  taskset -c 3 "$M" -m scripts.film_temperature_mat01 "$F" "$D" "$r"
  taskset -c 3 "$M" -m scripts.stagger_mat01 "$D" "$r"
done
"$P" -m scripts.score_temperature_mat01 "$D" "$F" "$D/native.gz"
"$P" -m scripts.score_stagger_mat01 "$D" "$D/stagger.gz"
```
