# Which silicon extinction estimate transfers at 810 and 830 nm?

At both wavelengths the existing **Schinke passive fit** met the extinction criteria against two transmission series, including both endpoints of each target interval. The Jellison fit missed both centres. This supports using the Schinke fit for an estimate of bulk loss under comparable conditions. It does not identify the absorption of Jellison's wafer. Real index, propagation through interfaces and transfer to arbitrary devices remain unverified here.

## A second transmission series

[Green and Keevers (1995)](https://doi.org/10.1002/pip.4670030303) p. 189 attributes the absorption coefficients from 460 to 1000 nm to [Weakliem and Redfield (1979)](https://doi.org/10.1063/1.326135), from samples 5.5 to 249 µm thick with a temperature correction from 26 °C to 300 K. The earlier abstract gives an experimental range of 298–473 K. We tested the processed Table I, p. 190. Page 191 gives estimated limits of ±4% with unspecified coverage. The discussion of merging data between 800 and 1000 nm follows the real-index extrapolation in Eq. 1. We interpret the explicit attribution of absorption on p. 189 as applying throughout this band. We did not use the real index.

[Green (2008)](https://doi.org/10.1016/j.solmat.2008.06.009) also uses Weakliem and Redfield. Eight of eleven k values agree within the reporting precision of α in 1995 and k in the later transcription, including 810 and 830 nm. This is separate transmission evidence relative to the two passive fits, with substantial prior information from related publications. No assumption of independent rows or uncorrelated errors is needed.

## Frozen predictions

A pass requires both |Δk| ≤ 0.0005 and relative error ≤ 15% against the target. Convert α in cm⁻¹ to k = α λ/(4π) with vacuum wavelength λ in cm. All 11 converted values agree with printed k allowing half a last place in both columns. No target values entered the forecasts.

| Predictor | Central passes | Including ±4% | Peak central absolute error | Peak relative |
| --- | ---: | ---: | ---: | ---: |
| Wang, 295 K | 11/11 | 11/11 | 0.0002334 | 5.58% |
| Schinke, 295 K | 11/11 | 10/11 | 0.0002026 | 4.25% |
| Schinke, conditional 300 K | 11/11 | 11/11 | 0.0000670 | 1.70% |
| Jellison, room temperature | 3/11 | 1/11 | 0.0020045 | 40.40% |
| Jellison passive fit | 4/11 | 2/11 | 0.0016076 | 40.69% |
| Schinke passive fit | 5/5 | 5/5 | 0.0002224 | 4.11% |

The 11 points span 740–840 nm every 10 nm. The Schinke fit supports only 800–840 nm here. Both fits are unchanged from the [earlier test](silicon-transfer-295-protocol.json). For Jellison the 770–800 nm points overlap oxide calibration. Only 780 nm passes centrally there for the original table. Outside that set only 820 and 840 nm pass. Only 810 and 830 nm have disjoint published limits across the Jellison and 1995 tables.

Varying both the complete predictor and target intervals leaves **0/11** joint passes for each original table. [Schinke Eqs. 22–24](https://doi.org/10.1063/1.4923379) at 300 K, with unchanged relative uncertainty, gives 3/11 at 820–840 nm. The temperature coefficient partly uses Green 2008. This is conditional sensitivity. Its uncertainty is omitted.

## What this means for power

For the unchanged Schinke fit, jointly requiring the 1995 and [Wang](https://doi.org/10.1007/s10765-013-1414-2) target endpoints gives worst |Δk| of 0.0003728 and 0.0004505 at 810 and 830 nm. At 800 nm it still fails against Wang at 0.0005832. Wang infers absorption using a literature real index. Its [830 nm thickness is ambiguous](wafer-si30-protocol.json), and 840 nm uses the thick wafer.

After scoring, we calculated the largest discrepancy in the fraction of intensity remaining after **any single path inside homogeneous silicon**. For k values a < b and x = 4π times path length divided by wavelength, the maximum of exp(−ax) − exp(−bx) occurs at x = ln(b/a)/(b−a). At any fixed length the extreme k values suffice. Direct propagation of the complex field and a scalar search agreed within 10⁻¹² on all 80 endpoint comparisons.

Against either transmission interval, the Schinke fit gives maximum absolute discrepancies rounded up to 2.643 and 4.102 percentage points at 810 and 830 nm. Including the published Jellison and Schinke intervals increases these to 17.099 and 18.016 points. These are conditional calculations for the listed intervals. They exclude reflection, interference, mode confinement and uncertainty in the fit parameters.

## Replay

[Registration](transmission-si30-protocol.json) · [Forecast hashes](transmission-si30-freeze.json) · [Power calculation](transmission-si30-power.json) · [All masks](transmission-si30.json.gz)

Use the original [local inputs](silicon-intersections-protocol.json) and [Green 2008 file](silicon-midpoints-protocol.json). No new tabulation is redistributed. The [PDF](https://bdt.semi.ac.cn/download/0.619706028395215.PDF) had SHA-256 `3e956ec95db5f949ed27f2c3604326a107999eb1af4c1236704fc5ed59208cfd`. Its embedded text matched the web table. Locally transcribe Table I to `datasets/si30/gk95.csv`, ASCII with LF and header `nm,alpha_cm_inverse,k`. Use integer nm, α with one digit before the decimal, two after, E then one exponent digit, k with three decimal places and a final newline. The initial binary arithmetic audit failed exact synthetic threshold checks. Rational inequalities corrected those checks without changing any measured decision.

```sh
python -m scripts.transmission_si30
python -m scripts.score_transmission_si30 "$(mktemp -d)/scores.json"
python -m unittest discover -s tests -p test_transmission_si30.py
```
