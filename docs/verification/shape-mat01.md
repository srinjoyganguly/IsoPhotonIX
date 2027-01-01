# Can additional passive resonances represent this silicon table?

The [original Jellison fit](silicon-source-fit.json) misses its held-out requirement of at most 15% relative extinction error. Its worst error is 17.14%. Even if we allow resonance positions inside the measured band, no one-to-four-pole Lorentz model meets all three engineering tolerances on the **14 training centres** together. The exclusion also holds on the complete 21-row table. The seven held-out centres alone exclude one pole under this test. For two or more poles that last question stays open.

This is a retrospective representability check on the [printed refractive indices](../../examples/material-fit/jellison-room-temperature.json) of the [1992 specimen](https://doi.org/10.1016/0925-3467(92)90015-F). It does not refit the measurements or change any prediction. The [previous shape test](silicon-local-protocol.json) excludes a more restricted model family on the held-out set itself.

## How the bound works

Write λ for vacuum wavelength in µm, f = 1/λ, x = f², and n + ik for complex index. For each damped Lorentz oscillator with resonance b, damping γ and strength Δ, the permittivity contribution is Δ b²/(b² − f² − iγf). The squared magnitude of its denominator is q(x) = (b² − x)² + γ²x. For m oscillators, Q(x) = ∏ q(x) is positive at every tested frequency. Since Im ε = 2nk,

    λ n k = Σ Δ b² γ / (2 q(x)) = H(x) / Q(x).

The numerator H has degree at most 2m − 2. The denominator has degree 2m. The other observable n² − k² has the same denominator and a numerator of degree at most 2m. This remains true for arbitrary positive resonance frequencies and damping rates, including narrow in-band oscillators. The high-frequency permittivity must be real.

At each wavelength we allow |Δn| ≤ 0.01 and |Δk| ≤ 0.0005. The latter already implies the 15% test for these rows. The data rectangle gives exact bounds a ≤ λnk ≤ b. A feasible fit must satisfy H − aQ ≥ 0, bQ − H ≥ 0 and Q > 0 there. We also tested the analogous inequalities for n² − k². For exclusion, the loss bounds alone sufficed in every case.

For example, the four-pole training certificate uses 12 of the 14 training wavelengths. It combines 17 inequalities with positive integer weights. All coefficients of Q and H cancel exactly. At least one strictly positive Q enters, which would force zero to be strictly positive. A larger pole budget, a tabulated model or a different specimen lies outside this conclusion.

## Rounding sensitivity

| Rows used | Pole counts excluded at the printed centres | With ±0.0005 rounding of both n and k |
|---|---|---|
| Seven held | 1 | None |
| Fourteen training | 1, 2, 3, 4 | 1 |
| All 21 | 1, 2, 3, 4 | 1 |

The third column lets each input vary by half a unit in the last printed place before applying the same engineering limits. This dramatically weakens the conclusion. The rounding interval has no experimental coverage interpretation. It does not replace [propagated measurement limits](silicon-paired-error-limits.json). The calculation says nothing about whether the sample is physically consistent with such poles within measurement uncertainty.

The [registered relaxation](shape-mat01-plan.json) checks both observables together and loss alone, covering 48 combinations. Outside the 22 exclusions, 24 exact rational-function witnesses and two lower-order witnesses padded with zero coefficients satisfy the relaxed inequalities. These witnesses need Q positive only at the requested samples and need not possess any physical Lorentz decomposition. The two four-pole searches on the seven held rows with both observables initially returned no verified witness. Their failed statuses remain in the [record](shape-mat01.json.gz).

## Verification and replay

An initial local implementation incorrectly offset the lower-degree loss numerator by a multiple of Q. The independent physical-coordinate check rejected the first certificate. The failed output, SHA-256 `e5be1417c888e324dc8184c18763feea1d7c60341843a21d7ae7d90bd5892245`, is excluded. After correcting that degree error, the [audit](../../scripts/audit_shape_mat01.py) reconstructed all 22 exclusions, checked every monomial in the original frequency coordinates by exact rational arithmetic, and evaluated a separate rational test material for each. A second reconstruction by [signed integer minors](../../tests/test_shape_mat01.py) reproduced each weight ratio independently. The two observable identities agreed with complex direct evaluation on 256 simulated materials at 21 wavelengths with peak-relative error below 2.07 × 10⁻¹⁵.

Run at the checkout root. The exact audit and tests require NumPy. Repeating the search used NumPy 2.4.6 and SciPy 1.17.1. Different optimiser versions can select different supports.

```sh
PYTHONPATH=. python -m scripts.audit_shape_mat01
PYTHONPATH=tests:. python -m unittest -v test_shape_mat01
PYTHONPATH=. python -m scripts.shape_mat01 fresh.gz
```
