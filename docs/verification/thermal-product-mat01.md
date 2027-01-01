# Predicting a thin film at an intermediate temperature

The [film tool](../../src/isophotonix/thermal_ellipsometry.py) checks how well two endpoint fits predict measurements at temperatures between them. It also tests whether the transmitted power stays above a chosen threshold when the film thickness varies. The [example](../../src/isophotonix/_thermal_example.py) uses 100 pairs of optical constants from [Wang et al.](https://doi.org/10.1063/5.0276240), supplied by Q. Zheng via the CC0 refractiveindex.info database. The archive records the revision, file URLs and SHA-256 digests.

## Try it offline

With IsoPhotonIX installed, choose a fresh destination.

```sh
python -m isophotonix.thermal_ellipsometry --example --temperature-c 45 \
  --thickness-tolerance-nm 4 --minimum-power .7 --vacuum-control -o study.zip
python -m zipfile -e study.zip product
(cd product && python replay.py)
```

Open `product/report.html` to toggle the spectra and inspect individual thickness decisions. The report works without JavaScript. Replay checks the archive and repeats the fit with the current installation. A different numerical stack can change the last digits. `manifest.json` records the versions and hashes. A successful export can contain failed scientific tests. Inspect `analysis.json` before using the predictions.

For your own measurements copy `input.json`, replace its `source`, and use `--input your-copy.json` in place of `--example`. Keep the same schema. Supply 3–25 increasing temperatures in °C and 11–201 increasing vacuum wavelengths in µm from 0.2 through 5. Each row of `n` and `k` corresponds to one temperature. Use dimensionless passive constants with 0 < n ≤ 20 and 0 ≤ k ≤ 20. Thickness is in µm in the JSON and the symmetric tolerance is in nm on the command line. Surrounding media have real refractive indices. In Python the same module provides `example()`, `analyse(study, **settings)` and `bundle(study, **settings)`. The last returns ZIP bytes.

## Close to an endpoint

At 25.00001 °C the example's hot contribution includes a pole below the supported strength of 10⁻⁸. The report keeps the full permittivity blend on the submitted wavelengths, including the weaker contribution. It explains the missing material and project files in `material_refusal`. Requesting `--vacuum-control` then saves the report and exits with status 1. A temperature exactly at either endpoint uses just that endpoint's fitted poles.

A boundary sweep covered 291 temperatures and all 20 wavelengths. Of these, 192 temperatures required sampled evaluation. An independent susceptibility sum and film characteristic matrix agreed on n, k, R and T within 2.67 × 10⁻¹⁵. The 45 °C example's analysis, report and exports stayed byte-identical. The source hashes in its manifest changed.

## Reading the example

The endpoint models at 25 and 65 °C each pass six reserved wavelengths. Interpolation of their permittivities passes all 60 pairs at 35, 45 and 55 °C. The limits are absolute errors of 0.01 in n and 0.0005 in k plus 15% relative error where k exceeds 0.0001. A static material is exported only when the optical gates pass. Post `planar-film.json` to the local `/api/materials/film` endpoint to recompute its spectrum.

**Thermal changes fail.** Across four consecutive 10 K intervals only 20/80 n slopes, 0/80 k slopes and 15/80 calculated reflectance slopes pass the [original tests](temperature-mat01.md). Reflectance assumes normal incidence from air onto a 224 nm film over a semi-infinite index of 1.45. There is no measured device spectrum or validated heating law.

**Thickness matters even at fixed temperature.** At 784.81 nm, transmitted power falls from 77.95% at 224 nm to 69.52% at 228 nm. Only the last ten of twenty sampled wavelengths meet 70% over the entire assumed 220–228 nm interval. The lowest observed value is 43.81% at 742.51 nm and 228 nm. Optical constants stay fixed. This test makes no inference about intervening wavelengths or manufacturing yield.

For a passive layer the denominator of the Airy power transmission contains a periodic term and a nondecreasing background. A maximum therefore lies in the last period or in the whole interval if shorter. The [search](../../src/isophotonix/_thermal_tolerance.py) subdivides that range and bounds linear interpolation error using the second derivative. A threshold inside a numerical bracket can remain unresolved. Floating-point guards do not constitute a directed-rounding proof. Independent scans of the full thickness range with refined local minima agreed on all 20 samples and 256 additional passive test cases. The widest bracket was 9.97 × 10⁻⁸ in transmitted power fraction.

## Separate Meep CPU check

`--vacuum-control` also prepares an editable **free-standing** film project when eligible. Running it requires the Meep CPU interpreter. Set `MEEP_PYTHON` to its executable. The check used serial PyMeep 1.35.0 double precision, one core and a launcher that set OpenBLAS, MKL and OpenMP to one thread before calling the same interpreter.

```sh
export CUDA_VISIBLE_DEVICES='' UCX_TLS=self
taskset -c 3 python -m isophotonix run product/vacuum-control.project.json \
  --data-dir product/state --output product/r320
```

Repeat as `product/r160` with a copy of the project changing only `studies[0].settings.resolution` to 160. Both meshes give nine valid bins. The electric amplitudes r and t refer to the film entrance and exit, respectively. All 45 errors decreased with refinement. **Fifteen complex amplitudes still fail** the 0.002 absolute limit.

| Finest native result | R | T | A | r | t |
| --- | ---: | ---: | ---: | ---: | ---: |
| Maximum absolute error | 0.001993 | 0.001910 | 0.0000886 | 0.003158 | 0.003660 |
| Passes out of nine | 9 | 9 | 9 | 1 | 2 |

The [follow-up control](thermal-product-mat01-yee.json) was registered after observing that failure. A separate open-lattice calculation of the discrete Lorentz response and tangential cell averages reproduces the raw amplitudes within 6.68 × 10⁻⁸ on both meshes. Extrapolating the complex amplitudes as (4 fine − coarse)/3 then recomputing powers gives a maximum error of 0.000157. This diagnostic leaves the native failures and application ceiling in place.

## Reproducibility

The [protocol](thermal-product-mat01-protocol.json) and [scores](thermal-product-mat01.json.gz) accompany the [independent checks](../../scripts/thermal_product_mat01.py). In a source checkout set `PYTHONPATH=src:tests:.`. Place `product` under the [temperature replay directory](temperature-mat01.md#replay) containing the five original tables and `temperature-freeze.json`. Run these commands with NumPy 2.4.6 and SciPy 1.17.1. The browser check also needs Playwright and Chromium.

```sh
python -m unittest -v test_thermal_product_mat01
python -m scripts.thermal_product_mat01 "$D" "$D/checked.gz"
node scripts/check_thermal_report_mat01.cjs "$D/product/report.html" "$D/screens"
```

A private 0.14.0a8 wheel with SHA-256 `78cafb5f4c209b5e38790fdb422a99945a83fd809eb468b89d30f776a44ed29a` produced the same 13-member archive as the source checkout, SHA-256 `6929e2e14efdd2bed28c9658ad580a392b9c738e90a6f1c33dff524407dd3059`. Both local film endpoints returned HTTP 200. All nine API export entries and the 320 cells/µm Meep arrays matched the source runs exactly. The r160 run used the source checkout. Initial tests caught incorrect CSV line breaks and clipped mobile tables. After correction the report passed keyboard, detail and width checks at 320, 390, 960 and 1440 pixels in headless Chromium 151.
