# The third layer still misses joint yield

[Protocol](third-si30-protocol.json) · [Frozen selection](third-si30-design.json.gz) · [Paired validation](third-si30-validation.json.gz)

The new search maximised the smaller predicted joint success probability under the same two Gaussian laws. Of 192 starts, 55 survived the radius search. The top eight from each of the two surviving orders and the old three-layer choice seeded 17 refinements. One line search failed. The selected synthetic design has real indices (1.80416, 1.1, 2.52129) and thicknesses (77.686, 104.210, 134.351) nm from the air side. No calibrated process or measured stack was used.

All nominal means passed. On 1024 fresh wavelengths the new design gave 0.001829 at normal incidence and 0.005085 at 45°. Passing joint yield required at least 8053 of 8192 draws in each law to reach a 95% Wilson lower limit of 98%.

| Stack | Shared passes | Lower limit | Independent passes | Lower limit |
| --- | ---: | ---: | ---: | ---: |
| Prior two | 7685 | 93.27% | 7724 | 93.76% |
| Prior three | 7373 | 89.33% | 7716 | 93.66% |
| New three | 7303 | 88.46% | 7628 | 92.55% |

Relative to the old three the new design gained one draw under each law and lost 71 and 89 respectively. Of the 889 shared failures, 886 failed TE at the longest wavelength and one at the shortest. The long-wavelength derivatives of TE45 power with respect to thickness were (−0.954, −0.622, +0.170) per µm. Shared thinning of the first two layers thus raises reflection locally. A linear estimate alone misses curvature near the pass boundary.

## Numerical limitation

With first two thicknesses fixed, the Fresnel amplitude is a ratio of linear functions of exp(i k d₃). Here k is twice the axial wavenumber. The power inequality reduces to a cosine threshold. We intersected the allowed intervals nearest the conditional mean for each channel with the physical bounds. For marginal thickness deviation σ = √13 nm and correlation ρ, conditional mean shifts by ρ/(1+ρ) times the sum of the first two errors. Conditional variance is σ²[1−2ρ²/(1+ρ)].

The central-interval approximation, ±6σ cutoff and finite quadrature are search heuristics. For shared noise, order 20 suggested 90.39% acceptance against the prior 88.03%. Order 48 reversed this to 89.41% against 90.01%. Order 256 gave about 89.25% and 90.07% after selection. This compromises the optimisation.

## Independent failure bound

For a separate check use the two extreme fresh TE45 wavelengths alone. Transform independent standard normals via the Cholesky factor of the thickness covariance. Subdivide [−4,4]³, bounding one-way characteristic matrices with integer intervals. Count only cubes meeting all physical constraints and certainly violating at least one endpoint throughout. For centre c and half-side h, a conservative lower density averaged over a cube is

    0.0634 (1 − (|c|² + 3h²)/131072)^65536

by Jensen's inequality, the mean squared radius |c|²+h² and 1−x ≤ exp(−x). The prefactor rounds down (2π)^(−3/2). At depth eight the certified failure mass exceeds 8.86% shared and 5.53% independent. Both arithmetic precisions independently exceed 2% already at depth seven. This excludes the selected point alone.

## Reproduce

GCC 13.3, Python 3.11, NumPy 2.4.6 and SciPy 1.17.1, one BLAS thread, two CPU workers. Including the prior interval solver renames its unused entry point and produces a compiler warning. Proof rows contain precision, shared flag, depth, largest interval discrepancy, visited, certified, unresolved and failure mass lower bound. Paired gains and losses use the old two-layer baseline unless marked otherwise.

```sh
d=$(mktemp -d)
python -m scripts.third_si30 "$d" "$d/design.gz"
cmp "$d/design.gz" docs/verification/third-si30-design.json.gz
python -m scripts.score_third_si30 "$d/check.gz"
python -c 'from scripts.score_third_si30 import *; print([fit.predict(x,256) for x in (fit.controls()[1],selected())])'
python -m unittest discover -s tests -p test_third_si30.py
```
