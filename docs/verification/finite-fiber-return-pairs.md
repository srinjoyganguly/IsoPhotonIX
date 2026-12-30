# Does the inferred reflection law depend on which grids calibrate it?

Retrospective sensitivity check after inspecting the 40 and 30 nm endpoint predictions at both withheld grids. Keep all signed spectra, masks and original verdicts. For each wavelength order the four grids as 40, 30, 35 nm and split. For each unordered calibration pair, predict both remaining complex reflections with the earlier prompt plus delayed model. Use the original independently predicted phases for one and two transits. Do not recalibrate phase. Require separation of the two calibration phasors ≥0.5 for each transit count at all five wavelengths before including a pair in a comparison.

Score all available complex returns, including weak ones. Report per-pair counts at |error| ≤0.005 and RMS over ten predictions. A law must pass every admitted comparison for grid-independent support here. These overlapping comparisons are dependent and do not add independent measurements. Verify with a separate complex linear solve. For each pair also report the largest sum of absolute interpolation weights. It bounds the output change per unit simultaneous bounded change in the calibration returns at fixed phase. It does not change any tolerance.

## Retrospective comparison

Run `python -m scripts.cross_taper_returns` from the checkout. The [uniform result](finite-fiber-axial35.json.gz) and [split result](finite-fiber-split.json.gz) bind the original complex inputs and forecasts. We excluded calibration on 35 and split together because their predicted phases are too close.

| Calibration grids (nm) | One transit passes / 10 | Two transits passes / 10 | RMS one / two | Maximum weight sum one / two |
| --- | ---: | ---: | ---: | ---: |
| 40, 30 | 8 | 9 | 0.004235 / 0.002436 | 1.152 / 1.975 |
| 40, 35 | 7 | 10 | 0.005801 / 0.002375 | 2.560 / 2.174 |
| 40, split | 7 | 9 | 0.004629 / 0.002576 | 2.645 / 2.235 |
| 30, 35 | 7 | 10 | 0.006731 / 0.002554 | 3.161 / 2.603 |
| 30, split | 7 | 9 | 0.005099 / 0.002684 | 3.050 / 2.524 |

Two transits give lower RMS for every admitted pair, but still miss three predictions. The one-transit model misses fourteen. Neither passes the all-pairs test. The largest two-transit error is 0.005923 on the 30 and split calibration. These results do not locate a reflector.
