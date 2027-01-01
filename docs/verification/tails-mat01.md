# How much guided power misses the end windows?

A [centred straight-guide control](tails-mat01-plan.json) compares signed pulse integrals in the original 1.25 × 1.5 µm aperture with a 4 × 4 µm square. At 0.64 cycles/µm the small window captures over 99.98% of the even pulse. For odd Ey it captures 93.14–93.16% at 24 cells/µm and 92.60–92.64% at 32. Across all 12 runs the two larger squares differ by at most 0.943%, and the largest plane change is 0.197%.

Suppose each symmetry's signed increment is entirely in the lowest mode of that symmetry. Correct the native increment by (1−u)/e + u/o where u is the [odd share](aperture-mat01.md), and e and o the measured even and odd fractions. The original and offset pole counts below each have 48 required comparisons. Three originals are unavailable.

| Launch | x = 1.75 µm | x = 2 µm |
|---|---:|---:|
| 0.64 | 34, 37 | 8, 8 |
| 0.61 | 45, 48 | 45, 48 |
| 0.67 | 7, 7 | 0, 0 |

At 0.64, x = 2 still falls 10.59–11.41% below the six-face increment. Using 0.61 shifts estimates up to 6.81% against 5% allowed. [The prediction fails](tails-mat01.json.gz). A separate calculation using only one reflected field in the cross product and extended precision recovered all counts and rates within 5.61×10⁻¹⁸ c/µm.

## Independent velocity check

MPB aperture fractions agree with the pulses within 4.33%. However, only 7/12 full discrete powers match the archived group velocity within 10⁻⁵ relative. [Cold solves](group-mat01-plan.json) at tolerance 10⁻¹⁴ agree with extrapolated frequency slopes to 8.02×10⁻⁶ or better for both the derivative and power. Four archived velocities miss this slope test. [Only 7/12](group-mat01.json.gz) pass all comparisons. Neither the numerical nor the mode attribution gate closes.

Use MP, PY and A from the [earlier replay](aperture-mat01.md#replay), including its projection and parity receipts. Start with fresh T and G directories.

```sh
mkdir "$T" "$G"
for b in 0 1; do "$MP" -m scripts.tails_mat01 "$T" 8 "$b" 64; done
for r in 24 32; do for b in 0 1; do for k in 64 61 67; do
  "$MP" -m scripts.tails_mat01 "$T" "$r" "$b" "$k"
done; done; done
"$MP" -m scripts.group_mat01 "$G" "$A"
"$MP" -m scripts.review_tails_mat01 "$T" "$A" projection.gz parity.gz tails.gz
"$PY" -m scripts.group_mat01 "$G" tails.gz group.gz
```
