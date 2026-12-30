# Could the monochromator explain the silicon discrepancy?

At 810 nm, Jellison gives k = 0.007 and Wang gives 0.00504. If the former curve described Wang's wafer, could averaging the transmitted light over nearby wavelengths bring the latter within tolerance? This is a retrospective sensitivity test. Wafer, temperature and measurement method differ between studies.

[Wang et al.](https://doi.org/10.1007/s10765-013-1414-2) report a 10 nm spectral resolution in §2.2. The exact shape and tails of the response matter. First allow **any** nonnegative weighting confined to ±5 nm. Solve their Eq. 2 inversely for apparent k at the central wavelength.

| Centre, thickness | Allowed k upper edge | Minimum A | Minimum B | Minimum C | C outside fraction, centre / tolerance |
| --- | ---: | ---: | ---: | ---: | ---: |
| 810 nm, 14.3 µm | 0.00554 | 0.006957 | 0.006424 | 0.005675 | 1.93% / 0.387% |
| 830 nm, 14.3 µm | 0.00454 | 0.004970 | 0.004537 | 0.003373 | 0 / 0 |
| 830 nm, 110 µm | 0.00454 | 0.004970 | 0.004696 | 0.004696 | 0.0306% / 0.00459% |

Numbers are lower bounds rounded down for the printed Jellison centres interpolated linearly. A uses fixed surface reflectance R and thickness d. B varies d, R and signal by up to 5%, 1% and 3% respectively, simultaneously. C additionally allows any residual interference phase. The last column bounds how much incident signal weight outside the support would be necessary, even allowing perfect transmission there. Zero leaves the explanation open. The 830 nm specimen is [ambiguous](wafer-si30-protocol.json). The 810 nm support touches Jellison's oxide calibration at 805 nm.

At 810 nm none of these mechanisms suffices under those assumptions. Allowing Jellison's rounding alone changes C's minimum to 0.005124, still above Wang's centre but within tolerance. Using the full Jellison limits or allowing arbitrary response across ±10 nm removes the exclusion at both wavelengths even in A. For the separate Schinke curve, A with ±5 nm gives agreement throughout the enclosure at every Wang target for the printed centres. The full published Schinke limits leave no such guarantee at any target. No original validation result changes.

## Why the bounds hold

Write y = exp(−4πkd/λ), with λ and d in the same units. The incoherent transmitted fraction is y(1−R)²/(1−R²y²). Within each segment k/λ is monotone or constant. In A this gives apparent k between the knot extrema of k/λ times the centre wavelength. B and C cover nominal R in [0.30, 0.37] in 512 bins, enclosing actual R across each band within ±1% of nominal. For a symmetric slab in air at normal incidence the two coherent extremes replace the denominator by (1±Ry)² and multiply the numerator by 1+(k/n)² for real index n. Use n ≥ 3.5. For each bin compare the possible measured transmission range with that required by the Wang target. Mixing in fraction f of outside light before the signal error replaces each in-band transmission T by a value in [(1−f)T,(1−f)T+f].

The first run stopped when a full-phase upper bound exceeded the nominal lossless incoherent prediction. The [signed inverse](band-si30-inverse.json) retains a negative apparent lower bound of −0.001278 for the 830 nm thin-wafer, ±10 nm Jellison error-limit case. It indicates model incompatibility at the bound. No gain is inferred. Independent interface solves, 128-phase averages and bisection differed by at most 8.89e−16, 1.95e−16 and 5.33e−15 respectively. Numerical padding is 1e−12 without directed arithmetic.

## Replay

Use the [registered inputs](band-si30-protocol.json) with the original local extracts, including the [prior input hashes](silicon-intersections-protocol.json).

```sh
python -m scripts.band_si30 datasets "$(mktemp -d)/result.json.gz"
python -m unittest discover -s tests -p test_band_si30.py
```

[Receipt](band-si30.json.gz) masks list A/B/C in order. R means the full enclosure meets both tolerances, C includes the centre, G reaches tolerance only, X misses. The sign marks centre inclusion separately. For 810 and 830 nm each detail lists k bounds followed by outside fraction bounds for the centre and tolerance. The latter uses both absolute 0.0005 and relative 15% simultaneously.

## What if the 20 nm band has a central peak?

In a [follow-up](centred-si30-protocol.json), let the spectral weight on either side decrease or stay flat away from the centre. Every such profile mixes uniforms extending out from the centre, even with asymmetry. To see this, integrate its horizontal slices. Enclose each side by 256 constant power bounds over equal cells. An average ending inside a cell lies between the adjacent prefix means of those bounds. All 27 enclosures nested inside the 128-cell results to numerical tolerance. Endpoints changed by at most 1.18e−5 in k.

For Jellison centres at 810 nm the minima in A, B and C are at least 0.006402, 0.005903 and 0.005044. Only C reaches tolerance, missing Wang's exact centre by less than half a last printed place at the bound. For 830 nm only A excludes agreement at tolerance for either thickness. Published Jellison limits again remove every exclusion.

Replay with the command above using `scripts.centred_si30`. The [27 rows](centred-si30.json.gz) follow the table order, then centres, rounding and published limits, then A/B/C. Each lists bounds, maximum endpoint change and the gate mask. G means some overlap, with centre inclusion indicated by +.
