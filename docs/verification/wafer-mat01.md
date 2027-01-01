# Tuning three racetracks on unseen dies

If one pilot determines the channel, can two nearby resonators both operate there? [Lu et al.](https://doi.org/10.1364/OE.25.009712) studied a 200 mm IME wafer made with 248 nm DUV lithography. Their [repository](https://github.com/lukasc-ubc/SiP-variability/tree/b96e26205358fef3215b9ea7316120d2fc388595) supplies measurements under MIT terms. We tested a separate channel assignment objective on the TE through spectra. The 0.30 nm tolerance is an assumption. We infer neither layer dimensions nor resonance order.

The [protocol](wafer-mat01-protocol.json) reserves whole dies. The training search over 107,970 triples was frozen in `136a43c` before scoring. Each target needs a resolved dip within tolerance of the pilot's nearest dip to 1550 nm. Both raw and smoothed traces must pass. Ties favour smaller layout diameter. The initial reader stopped on a different wavelength grid before scoring. The [amendment](wafer-mat01-grid.json) takes exact 10 pm samples common to all runs. A fresh extraction reproduced the training choices.

| Rule | Pilot / targets | Training | Held out | Second run |
|---|---|---:|---:|---:|
| Joint count | 443 / 442,444 | 13/16 | 12/18 | 1/4 |
| Product with common pilot | 443 / 442,444 | 13/16 | 12/18 | 1/4 |
| Layout diameter alone | 444 / 445,446 | 10/16 | 11/18 | 3/4 |
| Fixed 1550 nm | none / 442,444 | 1/16 | 1/18 | 1/4 |

The selected pair improved on fixed wavelength here. The held-out difference from layout alone is one die. Only 2, 5 and 6 have primary scans among the four second-run dies. Their selected joint decisions agree across runs. Against pilot 443 one of 183 individual tests changed. Earlier scans of three die 2 devices change none. A separate local reread using coordinate labels, scalar minima, exhaustive ranking and SciPy's Wilson interval verified all 2,321 scan inputs and selected masks.

The [receipt](wafer-mat01.json.gz) lists dies in mask order, with rows for target one, target two and both. The two-sided 95% Wilson lower bound is 43.75% for 12/18. Even 18/18 cannot clear 98%. This diagnostic assumes independent trials despite shared fabrication. Process qualification requires more wafers. This study leaves the synthetic coating yield failures open.

Obtain [IME_A4_2015_02.zip](https://media.githubusercontent.com/media/lukasc-ubc/SiP-variability/b96e26205358fef3215b9ea7316120d2fc388595/datasets/IME_A4_2015_02.zip) separately. The reader verifies its Git LFS hash before loading matrices. Replay on one CPU with NumPy 2.4.6 and SciPy 1.17.1.

```sh
PYTHONPATH=src:. python -m scripts.wafer_mat01 IME_A4_2015_02.zip replay.json.gz
PYTHONPATH=src:tests:. python -m unittest test_wafer_mat01
```

## Source and measurement audit

The [separate reread](wafer-mat01-audit.json) found that all 61 measurement labels coincide with GDS input markers. The archive's two coordinate files match the MAT metadata. In the layout 28 cells rotate by 270°. Using the actual racetrack centres from the two 500 nm × 4.5 µm straight sections preserved every selection. KLayout also confirmed marker locations and rotations. The layout describes nominal geometry.

All 2,321 companion plots have wavelength and power axes in nm and dBm. Their first and last points agree with the matrices within 2.28 × 10⁻¹³ nm and 8.31 × 10⁻¹¹ dBm. An initial reader took the penultimate point and failed on 234 scans. Reading the actual endpoint and decoding signed ticks individually resolved the parser failures. This cross-check tests file associations and units. The plots derive from the same acquisitions.

**Nineteen second-run scans contain implausible power approaching 415.32 dBm.** The [additional screen](wafer-mat01-overrange.json) flags 161,816 raw samples, including 13,114 on the analysis grid. These scans affect 17 devices on die 2 and two on die 3, outside the selected triples. Counting each flagged scan as a failed device preserves every selection and reported joint decision. The original one change in 183 individual comparisons against pilot 443 becomes **one in 166** when restricted to unflagged pairs. We could not establish the cause of these readings.

The [audit receipt](wafer-mat01-audit.json.gz) shows identical target and joint masks for raw-only and smoothed-only extraction in each row of the table. These methods share samples. The flags list negative second-run die ID, device ID, counts on the full scan, 1544–1556 nm and common grid, then peak power. Repeat rows for dies 2, 5 and 6 give unflagged counts, changes among them and changes with flagged devices forced to fail.

Replay also requires gdstk 1.0.0.

```sh
PYTHONPATH=src:. python -m scripts.audit_wafer_mat01 IME_A4_2015_02.zip audit.json.gz
```
