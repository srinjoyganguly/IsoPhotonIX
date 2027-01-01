# What went wrong at the two film probes

The [free-standing film control](thermal-product-mat01.md) at 45 °C missed 15 of 18 complex amplitudes at the app ceiling of 320 cells/µm. Testing one step lower found a separate bug. The original CLI at 319 exited 1 with a nonfinite measurement. The zero-width Fourier monitors returned exactly zero electric field even though both vacuum fluxes were positive.

## Reconstructing the field

The [registered repeat](point-film-mat01-plan.json) kept the 8 µm cell, +z incidence, Ex component, planes at ±1.5 µm, source, absorbing layers, Courant factor 0.5 and both sampling times. At odd resolutions each plane is halfway between adjacent Ex nodes. A span two cells wide places its central field sample at that same physical plane. Five of eight odd controls agreed with the average of two uncentred native samples. At 443 the one-cell native span returned three values. All three tests there remain unsuccessful under that comparison. The finite-span and original signed fluxes were identical in every repeat.

An [independent integral](point-film-mat01-time.json) sampled the live field at each physical plane on every step n = 1,…,N, accumulating Ex exp(2πifnΔt) Δt/√(2π). It confirmed the centre of the two-cell span in all eight odd cases, including both translations at 443, and in a separate five-sample span at 149. The largest difference was 5.61 × 10⁻¹⁴ relative to peak amplitude. The [probe sweep](point-film-mat01-domain.json) at one frequency covered all 305 resolutions from 16 to 320. At odd resolution the old point failed at 304/304 planes and the span centre agreed with the live integral at 304/304.

Even-grid results need a different interpretation. All 306 original points missed the raw-amplitude limit. Interpolation to adjacent cell centres and back multiplies a travelling wave by cos²(β/2), where β is phase per grid cell. For this vacuum lattice the [predicted factor](point-film-mat01-even.json) is 1 − 4 sin²(πf/(2r)), with r in cells/µm and f in inverse µm. Only 20/306 passed at 10⁻¹⁰ relative error after accounting for that factor. The pulse also has a finite observation window. The discrete vacuum wave equation at Courant 0.5 gives the twice-averaged sample at n as E(n+1) + E(n−1) − E(n). Its finite sum leaves an [endpoint term](point-film-mat01-endpoints.json). An extra time step, taken after the original measurement, confirmed this prediction at all 306 even planes.

The product leaves even fields unchanged. The common factor cancels from the ratios at 320 within 1.64 × 10⁻¹² for this device. It need not cancel from a spatial heating calculation. Replacing only the incident reference with the predicted nodal value changes integrated absorptance from 0.254469 to 0.254412 in the synthetic 192-cell/µm example. This sensitivity check leaves the measured profile and qualifications intact.

## Spatial refinement

A [discrete propagation model](refine-film-mat01-plan.json) made 2,950 predictions before the native runs, using the 224 nm temperature series at 25, 35, 45, 55 and 65 °C. Each integer resolution from 51 to 640 was tested separately at each temperature. The comparison target is a continuum film with the same Lorentz poles in vacuum. This checks numerical propagation, independently of whether the fitted material transfers to another specimen. No permitted app resolution meets the strict absolute limit of 0.002 across all nine frequencies for R, T, A, r and t. The model predicts the first passing mesh at 436 and a [reversal](refine-film-mat01-reversal.json) at 441 and 442 at each temperature. The final predicted passing interval is 443–640. Native runs above 320 were independent CPU simulations outside the application.

| Centred simulation at 45 °C | 319 | 320 | 435 | 436 | 440 | 441 | 442 | 443 | 480 | 640 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original passes out of 45 | 0* | 30 | 0* | 45 | 45 | 0* | 43 | 0* | 45 | 45 |
| Passes using the verified odd monitor | 26 | 30 | 44 | 45 | 45 | 44 | 43 | 45 | 45 | 45 |

An asterisk marks an unavailable observation with an all-zero field. Across all 22 centred cases the originals yielded 737/990 passes with 162/198 valid bins. With the odd repeats the totals are 896/990 and 198/198. The finest two resolutions meet all absolute limits at every temperature. Errors decreased in all 225 comparisons from 320 to 480 but only 223/225 from 480 to 640. The absorption error increased at one wavelength each at 25 and 35 °C. The strict monotonic requirement remains unmet.

To test registration independently, the [translation experiment](shift-film-mat01-plan.json) moved both faces by ¼ and ½ cell at 440–443 while preserving thickness and wavelength. The [frozen prediction](shift-film-mat01-forecast.json) anticipated that both shifts would remove the reversal. The original monitors yielded 180/360 passes with 36/72 valid bins. Using the independently verified odd repeats gave 360/360, in agreement with the forecast. Keeping the old front-face phase after translation passes only 10/72 reflected amplitudes. A [second transfer calculation](point-film-mat01-checks.json) checked all 2,950 predictions, and the 1,395 native pass decisions including the separate r149 challenge. No decision changed. The [per-run data](point-film-mat01.json.gz) distinguish originals, repeats and failed control shapes.

## Product checks

The original failure was reproduced by changing only the resolution of the 45 °C vacuum project to 319 before the [worker fix](../../backend/adapters/meep_causal_film.py). After the fix the CLI and SDK agreed at 149, 319 and 320 and on heating projects at 191 and 192. All nine frequencies in each run were valid. The 320 array archive remained byte-identical. Against independent runs, the worst field error was below 3.05 × 10⁻¹⁵ of peak and signed flux differed by less than 2.34 × 10⁻¹⁵ absolute. The heating examples passed their original closure checks with relative power residuals of 0.49% and 1.10%. None of these results changes the app ceiling, the independent bulk silicon transfer failure or the [temperature secant failures](temperature-mat01.md).

## Replay

Use a fresh directory `D`. Recreate `$D/product` and its 320-cell run from the [example](thermal-product-mat01.md#try-it-offline). The [native preflight](../../scripts/flux_si30.py) pins the serial double PyMeep 1.35.0 extension digest. Set `MP` to that environment's interpreter and `MEEP_PYTHON` to an executable launching it with the same one-thread limits. Use the SDK environment for `python`. All commands below start at checkout root. The example used NumPy 2.4.6 and CPU 3.

```sh
export PYTHONPATH=src:tests:. CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu UCX_TLS=self
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
film_native_check() { taskset -c 3 "$MP" "$@"; }
mkdir "$D/monitor"
python -m scripts.predict_film_mat01 "$D/product" "$D/refinement"
for t in 25 35 45 55 65; do
  for r in 320 480 640; do film_native_check -m scripts.refine_film_mat01 "$D/refinement" "$t" "$r"; done
done
for r in 319 435 436 440 441 442 443; do
  film_native_check -m scripts.refine_film_mat01 "$D/refinement" 45 "$r"
done
python -m scripts.shift_film_mat01 "$D/refinement" "$D/shift" forecast
for r in 440 441 442 443; do
  for j in 1 2; do film_native_check -m scripts.shift_film_mat01 "$D/refinement" "$D/shift" "$r" "$j"; done
done
for r in 319 320 435 441 443; do film_native_check -m scripts.point_film_mat01 "$D" "$r" 0; done
for r in 441 443; do
  for j in 1 2; do film_native_check -m scripts.point_film_mat01 "$D" "$r" "$j"; done
done
film_native_check -m scripts.time_film_mat01 "$D"
film_native_check -m scripts.domain_film_mat01 "$D/monitor"
film_native_check -m scripts.even_film_mat01 "$D"
python -m scripts.score_point_film_mat01 "$D" "$D/point.gz"
```

The original standalone scoring commands stopped when division by zero produced nonfinite values. The combined scorer retains all unavailable observations. To recheck the CLI create five copies with only the resolution changed.

```sh
python -m isophotonix material heat-example -o "$D/heat.json"
python - "$D" <<'PY'
import json
from pathlib import Path
import sys
d = Path(sys.argv[1])
for r in (149, 191, 192, 319, 320):
    source = d/("heat.json" if r in (191, 192) else "product/vacuum-control.project.json")
    cfg = json.loads(source.read_bytes())
    cfg["studies"][0]["settings"]["resolution"] = r
    with (d/f"proj{r}.json").open("x") as file:
        json.dump(cfg, file)
PY
for r in 149 191 192 319 320; do
  output="$D/monitor/after-$r"
  taskset -c 3 python -m isophotonix run "$D/proj$r.json" --data-dir "$D/state" --output "$output"
  python -m isophotonix material spectrum "$output" -o "$output.json"
done
python -m scripts.review_even_film_mat01 "$D" "$D/checks.json"
python -m unittest -v test_point_film_mat01 test_refine_film_mat01 test_shift_film_mat01 test_even_film_mat01
```

The final review checks the original acquisitions and the combined scorer against the committed per-run record, then compares complex amplitudes by solving a four-amplitude continuity system in the continuum and propagating a 2 × 2 discrete transfer matrix. All input digests must match. The numerical comparisons do not establish that a build with a different library, monitor implementation or precision behaves identically.
