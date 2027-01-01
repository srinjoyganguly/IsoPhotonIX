# Does cancelling an unknown background change the thermal readout?

[Vega-Flick et al.](https://doi.org/10.1063/1.4968610) used a 532 nm probe with a coherent reference on a 340 nm nanoporous silicon membrane. This provides an explicit heterodyne control for the [earlier ambiguity](diffraction-si30.md). Their effective diffusivities were 0.18 cm²/s from Monte Carlo and 0.15 cm²/s from the thermal grating measurements. The latter is a dependent check.

## Two grating periods

At fixed diffusivity D the contrast decays as exp(−Dq²t) with q = 2π/period. Thus the 3.2 and 10 µm signals should coincide when compared at equal q²t if they respond linearly with the same normalized background. Intensity of the diffracted beam alone would decay twice as fast.

Using the printed zero, the [registered comparison](thermal-mat01-protocol.json) misses the 0.05 gate by a wide margin. The largest absolute difference between normalized traces is 0.09876. We then [tested](thermal-mat01-offset.json) whether a constant baseline could explain this. Let Yᵢ be the average of block i. We compare (Yᵢ − Y₆)/(Y₀ − Y₆), which cancels gain and offset separately for each trace. Block 6 is now calibration. The largest difference drops to 0.02585 across both extractions and all available shifts.

| Readout | Largest error using printed zero | After cancelling a constant |
|---|---:|---:|
| Linear, Monte Carlo D | 0.06994 | 0.04567 |
| Squared, Monte Carlo D | 0.31607 | 0.23624 |
| Linear, measured D | 0.09824 | 0.01453 |
| Squared, measured D | 0.25111 | 0.18144 |

A separate feasibility test lets each normalized model mᵢ predict 1 + p(mᵢ − 1) with one positive p for all shifts and blocks in that trace. The admissible intervals overlap for linear response within each period, never for squared. This supports linear readout conditional on the baseline. It cannot identify an actual detector offset.

**Coverage remains incomplete.** The [digitisation](thermal-mat01-readout.json) uses Fig. 1c of the [manuscript](https://arxiv.org/pdf/1610.01530), object 169. Tick residuals reach 0.494 ns and 0.00124 in normalized intensity. A label arrow obscures part of the first test block on the long trace and overlapping traces obscure the final blocks. Linear interpolation bridges up to four missing columns. Only seven of nine long-period blocks remain, eight for the alternate colour rule. The short trace has multiple candidate groups in six columns, eight for the alternate rule. Keep all original failures.

## Transfer to Schmotz Fig. 3

The [same diagnostic](thermal-mat01-transfer.json) gives a worst error of 0.03855 for linear response at 136 W/(m K), rising to 0.06556 at 109. For squared response every conductivity in 109–163 misses by at least 0.11655. With r the decay factor per block, predicted contrast (rⁱ−r⁶)/(1−r⁶) is monotone in r separately for each i. Cancelling 1−r gives a ratio of sums of powers. For i below six it is the fraction of weight in the highest powers, increasing in r. Above six it is minus a ratio whose numerator contains only higher powers. Endpoints thus bound each block. This separate 488 nm experiment lacks an identified reference.

## Replay

Use the two linked editions, namely the Vega-Flick manuscript and [Schmotz article](https://d-nb.info/1105383997/34), with NumPy 2 and SciPy. Each output must be new.

```sh
python -m scripts.thermal_mat01 vega-arxiv.pdf Schmotz.pdf result.gz
python -m unittest discover -s tests -p test_thermal_mat01.py
```

The [receipt](thermal-mat01.json.gz) follows table order, short then long, shifts −1, 0, +1 ns. Support uses o for complete, g for an interpolated gap and X for missing. Dots mark calibration or unscored comparisons. Eight finite-volume heat simulations passed the numerical checks with fine amplitude error below 0.000268 K per initial kelvin. A separate spline integration and scale feasibility audit confirmed all 44 error maxima within 2e−15.
