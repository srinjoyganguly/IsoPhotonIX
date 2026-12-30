# What silicon extinction uncertainty changes in a film

At 810 nm the measured central extinction coefficients differ by 0.002136. Their printed rounding increments alone cannot explain the difference at the original engineering tolerances. How much could the separate experimental limits change the predicted power?

Run from the project root with Python 3.11 and the API dependencies installed.

```sh
isophotonix material compare-tables examples/material-fit/silicon-295K.json \
  examples/material-fit/jellison-room-temperature.json \
  --k-step-left 1e-7 --k-step-right .001 --thickness-um 1 --bundle comparison.zip
```

Open `silicon-power.csv` and `rounding.csv`. The ZIP also includes inputs, a reference, the standard-library calculation, a notebook and source information. Change a thickness in `inputs.json`, then run `python compare.py` from the extracted directory. Compare the new `calculated-*.csv` files with the originals. Changing source samples suppresses attribution of the published limits. The one-pass power ratio excludes interfaces. R, T and A include both interfaces and interference in a planar slab in air under normally incident unit power.

## One prediction for two intervals

A nonnegative prediction must differ from a reference extinction k by at most 0.0005. Above k = 0.0001 the difference must also be at most 15% of k. Possible agreement takes the union of allowed predictions within each interval, then intersects the two sources. Robust agreement takes the intersection throughout each interval. Test both one-sided limits at the relative threshold. A blank pair in the CSV represents an empty set. A nonempty pair alone cannot show that a passive causal model exists across wavelengths.

At each of the four independent wavelengths, some reference value in each published interval permits a common prediction. At none does a common prediction meet the tolerances throughout both intervals. Jellison's error limit alone is already wider than the absolute tolerance. The 800 nm calibration row remains separate. Schinke's expanded uncertainty at 295 K and Jellison's propagated error limit have different coverage conventions. The 293–303 K sensitivity varies only Schinke and assumes unchanged relative uncertainty. No statistical pooling or fit enters this comparison.

## Thickness changes the effect of loss

Hold each real index and thickness fixed. Vary the extinction continuously within its own interval and bound the resulting powers. The minimum separation in A is a fraction of incident power.

| Thickness (µm) | 810 nm, 295 K | 810 nm, sensitivity | 830 nm, 295 K | 830 nm, sensitivity |
| --- | --- | --- | --- | --- |
| 0.05 | 0.00034 | 0.00025 | 0.00026 | 0.00018 |
| 0.5 | 0.00325 | 0.00248 | 0.00204 | 0.00129 |
| 1 | 0.00964 | 0.00518 | 0.02023 | 0.01795 |
| 8 | 0 | 0 | 0 | 0 |
| 40 | 0.01517 | 0.01210 | 0.05529 | 0.04919 |

A zero only indicates that the calculated enclosures overlap. The other two independent wavelengths show no separation in A at these thicknesses. This conditional calculation does not include uncertain real indices, thermal shifts in n, oxide errors, sample differences or correlations. It cannot establish which source best describes another wafer.

## Independent calculation

For a twice differentiable power P(k) with curvature bounded in magnitude by M, the interpolation error on a step h is at most M h² / 8. The implementation bounds derivatives of the complex interface and propagation factors, then differentiates the two field equations. It enlarges power intervals by that error and a floating-point allowance of 2 × 10⁻¹². This is a numerical enclosure without formally directed arithmetic.

The independent check solves the four electric and magnetic interface equations and integrates dissipation inside the film. The 75 intervals each used 1,025 samples. No sampled power escaped. Maximum energy imbalance was 1.56 × 10⁻¹⁵, maximum centre disagreement 2.09 × 10⁻¹⁴ and maximum enclosure slack below 1.00 × 10⁻⁵. These are numerical controls on the conditional calculation. No new measurements were introduced.

See [registration](power-si30-protocol.json) and [compressed results](power-si30.json.gz). The checker also tests both input orders and the 9- and 21-row Jellison grids against the pinned original comparison.

```sh
out=$(mktemp -d)
git show fd5a571:backend/material_comparison.py > "$out/v1.py"
python -m scripts.check_power_si30 "$out/v1.py" "$out/result.json.gz"
```
