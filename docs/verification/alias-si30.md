# Why a fitted ring line appears to grow

One full-receiver estimate of the upper line grew at 32 cells/µm. It came from the rank-six matrix pencil in the 60–160 µm/c window. We can reverse that sign while holding the upper probe combination fixed.

## Separating angular orders failed

In the [angular replay](angular-si30.md), let N and S be Ey north and south, E be Ex east. For a cosine expansion of the radial field from north, orders divisible by four contribute in proportions (1, −1, 1). Odd orders give (1, 1, 0), and the remaining even orders give (1, −1, −1). We checked the implied reconstruction against all three sampled traces.

In the [registered test](alias-si30-protocol.json) we started with orders 12–14. At both angular sample counts, the sign went negative precisely when we restored the remaining multiples of four. But halving angular sampling changed the order 12 projection by up to 22.10%, above 1%. Adding just the six nearest ±4 partners produced an extra growing line on the coarser spatial mesh. Attribution to particular orders fails.

## An exact three-probe test

We [inverted the three proportions](probes-si30-protocol.json) directly. In each training window we fitted each combination to one damped sinusoid and a constant. Restoring 0, 25, 50, 75 and 100% of only the lower combination's residual, from (N − S + 2E)/4, gave upper pencil rates of **49.46, 19.06, −10.51, −39.28 and −67.27** in 10⁻⁶ c/µm. The upper combination alone gave 49.46. Restoring all residuals recovered −28.07.

All 132 fits across both meshes, three windows, eleven interventions and two estimators returned valid branches. The sign and monotonicity checks passed. Maximum relative held-out L2 error against original fields was 3.58%. A good field prediction can therefore coexist with a sign error in a weak fitted pole. This diagnostic concerns the estimator. It cannot determine physical gain or a bus coupling coefficient.

## Replay

Use the [same environment](flux-si30.md), angular directory D, its detail file A, original flux directory F and Cartesian triplet details H. Run with fresh output names.

```sh
python -m scripts.alias_si30 "$D" "$A" "$F" "$H" "$D/orders.gz"
python -m scripts.probes_si30 "$D" "$F" "$H" "$D/combinations.gz"
```

[Angular masks](alias-si30.json.gz) · [Probe checks](probes-si30.json.gz). Mesh first, then angle count or window. Probe counts are valid sign patterns and successful original, two early and late forecasts out of 22 per window.
