# Can one mixture meet both registered shifts?

Retrospective after both 1.45 µm cases and the 24-cell second crop. The approximate bounds from the first crop appear close. For each prediction intersect 0 ≤ w ≤ 1 with |axis + w(diagonal − axis) − measured| ≤0.30 nm, matched crop and group index. Require all conditions including the translated diagonal, then both meshes. Do not choose a weight. Repeat with each measured shift allowed ±0.10 nm (half a 0.10 nm sample at each peak) as sensitivity only, holding the forecasts fixed. Neither test replaces the original criteria.

## Results

All 24 [tangent controls](ring-oblique30.md) pass the numerical checks. Electric inverse iteration brackets the two smaller-crop unshifted diagonal roots at zero height offset within 10⁻⁶ in index. [Shifts in nm](ring-oblique30.json.gz) use the same column order below.

| Cells/µm | Axis | Diagonal | Translated diagonal | Measured |
| --- | --- | --- | --- | --- |
| 24 | −6.378…−6.361 | −4.615…−4.602 | −4.154…−4.142 | −5.60 |
| 28 | 9.428…9.444 | 8.326…8.340 | 8.313…8.328 | 8.60 |

The diagonal changes overshoot the required correction on both meshes. Both diagonal tests pass at 28 only. Each hull contains its observation. A common w fails (24 ≤0.478138, 28 ≥0.492812), but allowing sampling uncertainty gives overlap 0.402235–0.523218.

From the checkout with the original datasets and one SciPy CPU thread, use an empty directory D.

```sh
set -e
for r in 24 28; do for c in 1.45 1.65; do for z in 0 0.5; do
  for k in bus tangent shifted; do
    python -m scripts.ring_oblique30 datasets "$r" "$c" "$z" "$k" "$D/$r-$c-$z-$k.json"
  done
done; done; done
python -m scripts.review_ring_oblique30 datasets "$D" "$D/check.gz"
```

## Finer extrema

`python -m scripts.ring_subbin30 datasets` repeats the interval test at the final time then over all nine window pairs. A 0.0025 nm search in the original interpolated modal basis brackets each peak. Differentiating the Fourier sums gives final shifts −5.632882 and +8.614639 nm. Independent centred differences agree within 3.42 × 10⁻¹⁰ nm.

The allowed fractions remain disjoint at final time (24 ≤0.463315, 28 ≥0.479553) and across windows (≤0.461913 and ≥0.481443). At 28 cells/µm the first diagonal passes 36/36 comparisons. The shifted one passes 20/36, only 2/4 at final time. Its worst error is 0.303639 nm. Neither diagonal passes at 24. This sensitivity test leaves the original decisions intact. It does not exclude a more general angular response.
