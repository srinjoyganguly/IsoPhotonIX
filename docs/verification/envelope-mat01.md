# Why more above-band poles cannot reproduce the silicon loss peak

The [Jellison table](../../examples/material-fit/jellison-room-temperature.json) has a local extinction peak at 795 nm. Any finite sum of positive damped Lorentz terms meeting the engineering limits on just **three training samples** requires a resonance inside the measured band, even after allowing for rounding. This is a constraint on representing printed values. It provides no evidence for such a resonance in physical silicon.

| Rows at 785, 795 and 800 nm | Required wavelength of at least one resonance | Minimum b/γ | Minimum share of 795 nm loss in the wider region |
|---|---:|---:|---:|
| Printed | 783.537–806.981 nm | 33 | 20.1693% in 772.557–819.520 nm with b/γ ≥16 |
| Half-place rounding | 779.210–811.790 nm | 24 | 12.0092% in 764.326–829.691 nm with b/γ ≥12 |

Here b and γ are undamped frequency and damping in cycles/µm. The [dictionary](../../backend/material_fit.py) and [continuous search](../../backend/material_fit_refinement.py) allow wavelengths no longer than 711.54 and 732.68 nm for this band. Replaying both via `isophotonix.materials.fit_optical_table` reproduces the [held errors](silicon-source-fit.json). At the training peak they predict k of 0.006261 and 0.006287 against 0.009. The training constraint does not alter the 17.14% held error of the continuous fit or establish its cause.

## Derivation

For wavelength λ in µm write x = 1/λ². Each term contributes a positive constant divided by q(x) = (b² − x)² + γ²x to L = λ n k, as in the [earlier shape test](shape-mat01.md). For the two outer points use weights w and 1 − w that interpolate x at the centre. Their weighted mean q is exactly q₀ + D, where D is the product of the two positive centre-to-edge distances in x.

By convexity the weighted mean of 1/q is at least 1/(q₀ + D). Thus the outer mean L divided by central L bounds from above the average of q₀/(q₀ + D) weighted by central loss shares. For the printed triple w = 0.327051. Taking both outside L values as high and the central one as low as allowed by |Δn| ≤0.01 and |Δk| ≤0.0005 gives ratio ρ = 0.731076. The relative k limit is looser on these rows.

For ρ < 1, some pole needs q₀ ≤ R = Dρ/(1−ρ). Outside q₀ ≤ 4R each term costs more than 4ρ/(1+3ρ) in the average. Hence at least 3(1−ρ)/4 of the loss lies inside. We bounded wavelengths and b/γ independently over each region, rounding conservatively. Half-place rounding adds 0.0005 to each absolute tolerance for a sensitivity test. [Reported measurement limits](silicon-paired-error-limits.json) are a separate question.

## Replay

The [registered](envelope-mat01-plan.json) triple counts with ρ < 1 are 94/364 training, 6/35 held and 311/1330 pooled. Under rounding these become 42, 0 and 87. The held rows alone give no comparable exclusion under rounding. These overlapping triples are dependent. Exact rational and 60-digit checks agree. Tests include a single pole attaining equality, exact damping extrema and 256 generated passive sums.

```sh
export PYTHONPATH=src:tests:.
.venv/bin/python -m scripts.envelope_mat01 fresh.gz
.venv/bin/python -m unittest test_envelope_mat01 test_shape_mat01
```

[Entries](envelope-mat01.json.gz) give zero-based centre, left and right indices, bounds for R and 4R as [minimum pm, maximum pm, minimum b/γ], then the loss-share bound in parts per million. Each centre retains the tightest R. A lone index means no constraint.
