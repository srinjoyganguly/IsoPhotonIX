# Can thickness variations explain the static discrepancy?

[Schmotz et al.](https://d-nb.info/1105383997/34) measured the transmission of a 340 nm silicon membrane at 488 nm. They discuss thermal expansion, residual oxide and roughness on p. 1. Their dotted comparison in Fig. 1a uses a separate model at 300 K. Here we revisit Fig. 1b, where the [bare film calculation](diffraction-si30.md) missed 62 of 133 marker centres under either Franta interpolation law.

A retrospective minimax search over thickness mixtures identified two useful markers, indices 3 and 111 counting from zero in PDF drawing order. Their transmission falls by 0.20562 between about 305.54 and 431.64 K. Even allowing any nonnegative thickness, a synthetic linear expansion coefficient from 0 to 10 ppm/K and a fixed incoherent mixture of such columns, the predicted drop is smaller by **more than 0.080**. At least one endpoint misses by more than 0.040 against the original 0.025 limit.

## Checking a continuum

Let d denote thickness in µm, n + ik the silicon index, λ = 0.488 µm, a = 4πk/λ, b = 4πn/λ, v = exp(−ad), and C the squared complex amplitude reflection coefficient of the air interface. At normal incidence the coherent transmitted power fraction is

    T = |1−C|² v / |1−C v exp(ibd)|².

The denominator is at least (1−|C|v)². The corresponding upper bound on T times [a + 2|C|v√(a²+b²)/(1−|C|v)] bounds |dT/dd|. Both bounds decrease with d. Subdivide the ranges of thickness at 300 K and expansion until the derivative bound excludes both error targets. Use the attenuation bound directly beyond 10 µm. Fixed spatial averages preserve the drop bound. The [results](membrane-mat01.json.gz) include the symmetric half-difference and a second weighting of 0.47, −0.53.

A separate calculation bounds attenuation, phase extrema and interface variation while allowing expansion to vary independently at the two temperatures. Both exclusions hold at the marker centres. Allowing ±1.4 K and ±0.0025 per marker for symbol size preserves the 0.025 exclusion. The 0.040 test becomes inconclusive for linear interpolation near 282.992 nm.

These numerical enclosures use extended precision checks and 2 × 10⁻¹⁰ slack in power. An initial symbol check stopped at a PDF carriage return. After parsing it, symbol half-widths plus tick errors were below 1.26 K and 0.0023. Direct field matching at both interfaces agrees within 1.34 × 10⁻¹⁵ in 240,012 checks across both markers and laws, thicknesses 0 to 10 µm every 0.5 nm, and expansion coefficients 0, 5 and 10 ppm/K. The calculation omits changes in optical constants between samples, coatings, scattering and illumination changes. The symbol test does not quantify experimental uncertainty.

## Replay

Use the [CC0 tables and software](diffraction-si30.md#replay) with `Franta-300K.yml` under `franta`, the others under `thermodiffraction`, and `Schmotz.pdf` at their common root R.

```sh
PYTHONPATH=src:. python -m scripts.membrane_mat01 "$R" result.gz
PYTHONPATH=tests:. python -m unittest test_membrane_mat01
```
