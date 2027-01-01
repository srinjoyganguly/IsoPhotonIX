# Simulate measured silicon films and finite ridges

Studio, `isophotonix material fit` and `isophotonix.materials.fit_optical_table` report the same evidence. The `qualified` flag covers interpolation within the input table. Inspect `qualification.series` for comparisons of extinction against other specimens. Each comparison checks both the central value and the uncertainty endpoints. When local poles differ beyond the registered tolerance, `state` is `unverified`. Any `archived_series` then describes only the historical fit. A missing comparison cannot count as a pass.

Studio fits a passive dielectric to a local table of refractive index *n* and extinction coefficient *k*. Choose the measured-material starter in **New project**. Choose a published silicon table or load a JSON table containing a name, source, strictly increasing vacuum wavelengths in µm and paired *n* and *k*. Positive *k* means absorption for exp(−iωt). Each bundled table identifies its publication, transcription revision and license.

1. Choose fixed candidate frequencies or continuous refinement and evaluate the held-out wavelengths. The remaining wavelengths determine at most two damped Lorentz oscillators. The plot distinguishes measured, fitted and withheld values. Relative absorption checks use a *k* floor of 10⁻⁴.
2. Inspect the peak held-out errors and parameter diagnostics. Using a failed fit for an exploratory film requires explicit selection.
3. Choose Meep CPU, film thickness, illumination band and mesh. **Average tangential susceptibility over cells** integrates the physical film width across native tangential electric samples at its faces. The alternative applies to this normal-incidence planar study. The spatial heating option uses the native block.
4. Prepare and create the project. Under **Studies & results**, run the film, then inspect signed amplitudes, reflection, transmission, absorptance and the native field. **Original measured material** checks subsequent edits against the recorded material and repeats the original fit.
5. Download the fit Python and notebook for the source table, split, coefficients, numerical implementation and CSV. The completed film has its own native simulation export. The editable design and native project export retain the fit inputs.

```sh
isophotonix material fit --example silicon-295K --method continuous-variable-projection --weighting absolute-and-relative -o fit.json
isophotonix material fit-film --example silicon-295K --method continuous-variable-projection --weighting absolute-and-relative --thickness 0.35 --resolution 256 --band 0.81 0.95 --interface-sampling tangential-cell-average -o silicon-film.json
isophotonix project validate silicon-film.json
isophotonix run silicon-film.json --output silicon-film-run
isophotonix material spectrum silicon-film-run -o measured-spectrum.json
isophotonix material fit-export --example silicon-295K --method continuous-variable-projection --weighting absolute-and-relative -o fit.zip
```

Choose a new path for each output. Python provides the same operations through `isophotonix.materials`.

## Calibration and limits

For the 295 K table, the original fixed-frequency model missed the 15% held-out relative absorption limit at 16.09%. Continuous refinement with mixed weighting reduced the error to 8.55%. All six retrospective same-table cases passed. The independent nine-point Jellison comparison missed all three limits, with up to 30.65% relative absorption error. The underlying publications have nonoverlapping absorption intervals at 0.810 and 0.830 µm under the registered tolerances. The individual oscillator parameters also remain underdetermined. [Independent material and oscillator controls](CONTINUOUS_PASSIVE_FITS.md) · [Schinke et al.](https://doi.org/10.1063/1.4923379) · [Green](https://doi.org/10.1016/j.solmat.2008.06.009)

Meep ordinarily smooths the instantaneous part of the dielectric at a material interface. In this one-dimensional study, Ex lies tangent to both faces. Integrating the instantaneous permittivity and each Lorentz strength over the same electric-field cells preserves the represented thickness. For the original fit at 256 cells/µm this reduced maximum signed complex-amplitude error against its own analytical slab from 0.08450 to 0.00785. Against the separate prediction from interpolated measured optical constants, maximum R/T error fell from 0.05246 to 0.00758, and eligible phase error from 0.08729 to 0.01420 rad. Higher resolution alone did not reliably improve the original treatment. [Registered test](verification/material-film-interface-protocol.json) · [Ten native acquisitions](verification/material-film-interfaces.json.gz) · [Meep interface documentation](https://meep.readthedocs.io/en/latest/Subpixel_Smoothing/#what-about-dispersive-materials)

With the continuously refined model at 256 cells/µm, the corresponding maximum discrepancies against the source-table slab solution were 0.006394 in R/T, 0.007761 in complex amplitude, 0.001196 in absorptance and 0.009354 rad in eligible phase. This comparison includes material-fit and numerical scattering errors. The laboratory measurements provide optical constants. The film transmission and reflection are simulated. [Original native-block failures](verification/measured-material-film.json) · [Refined native-block comparison](verification/measured-material-refined-film.json) · [Installed Studio measurement](verification/measured-material-studio.json) · [Python and notebook replays](verification/measured-material-film-replays.json)

## Finite silicon ridge with an electric-field probe

In the measured-material starter, choose **Refine continuous frequencies** and **Absolute and relative error**, then evaluate the held-out wavelengths. Set **Study geometry** to **Finite 3D ridge with a field probe**. The original 295 K measurements span 0.80–0.96 µm. Studio rejects 1.55 µm because that would extrapolate the fitted model. At 0.95 µm, choose an execution target, prepare the ridge, and create the project. The fitted material, 550 × 200 × 170 nm solid, source and point probe are editable. Under **Studies & results**, compare the current material with its original fit, run the field study and open the measured Ex, Ey and Ez traces.

```sh
isophotonix material fit-ridge --example silicon-295K --method continuous-variable-projection --weighting absolute-and-relative --wavelength 0.95 --target meep/cpu -o ridge.json
isophotonix project validate ridge.json
isophotonix run ridge.json --output ridge-run
```

The same starter accepts `fdtdx/cpu` and `fdtdx/gpu`. Each target plays the fixed impressed Ey current on its native grid. In the measured 25 nm grid, the current was placed at (−0.175, 0.0125, 0) µm and the electric field was sampled at (0.18, 0.025, 0.015) µm. Meep returned 72 native probe samples over 15.0104 fs. Both the downloaded Python and notebook reproduced all 13 saved arrays exactly. Preparing the same physical ridge by importing a fitted material into an existing solid also reproduced all 13 arrays. [Installed ridge wizard](verification/fitted-ridge-wizard.json) · [Meep source and notebook verification](verification/material-library-meep-replays.json)

The matched FDTDX run advanced 614,400 cells through 315 steps and recorded 316 probe samples over 15.0143 fs. Its CPU and RTX 3080 Ti Laptop GPU runs used the same solver versions, source, material labels, permittivity, time axis and oscillator coefficients. The largest relative L2 difference over native final-field components was 2.82 × 10⁻⁶. The largest across the three probe traces was 3.31 × 10⁻⁶. Across all three probe components the largest difference in phase of the finite observation at 0.95 µm was 3.38 × 10⁻⁷ rad. These are same-solver device comparisons. Meep uses a different time step and field interpolation, and the material fit's external absorption uncertainty still applies. [Comparison criteria](verification/fitted-ridge-target-protocol.json) · [Paired signed field data](verification/fitted-ridge-native-targets.json)

| FDTDX target | Compilation (s) | Synchronized stepping (s) | CUDA event (s) |
| --- | ---: | ---: | ---: |
| CPU | 0.571 | 9.597 | — |
| NVIDIA GPU | 0.624 | 1.006 | 0.998 |

These timings cover one geometry and one acquisition per target. The saved CPU and GPU Python/notebook replays also retain each route's raw numerical arrays. [CPU reruns](verification/material-library-cpu-replays.json) · [GPU reruns](verification/material-library-gpu-replays.json)

## Compare two measured tables in Studio

Choose **New project → Measured optical constants → Compare independent optical measurements**. The Schinke/Jellison example shares five exact wavelengths. At 810 and 830 nm the allowable extinction ranges are disjoint even after using the last printed digits. Inspect each interval and its minimum worst error, then vary film thickness to see the resulting absorption predictions from the two tables. Reporting-step controls describe rounding precision. Python and notebook exports preserve both measurements and the chosen inputs. The same comparison can be exported with `isophotonix material compare-tables … --bundle comparison.zip`. [Browser and executed exports](verification/material-table-studio.json) · [Exact physical intervals](verification/silicon-table-feasibility.json)

The comparison window separates **possible** agreement for some values in each rounding interval from **robust** agreement over both complete intervals. The film chart uses the published extinction limits, independently of the rounding inputs. Select a wavelength to read the two ranges. Switch between absorption, reflection, transmission and internal power, or vary the Schinke temperature from 293 to 303 K. Only extinction varies. At 1 µm film thickness and 295 K the calculated absorptance bounds are separated by 0.964 and 2.02 percentage points at 810 and 830 nm respectively. A different thickness can change that conclusion. The 800 nm calibration row is excluded from the independent counts. The exported ZIP includes `rounding.csv` and, for these identified sources, `silicon-power.csv`. [Power checks](verification/power-si30.md)

The ISFH author dataset reports 295 K expanded absorption uncertainties (coverage factor 2) of 6.0% at 810 nm and 5.1% at 830 nm. Converting the measured intensity attenuation to the imaginary index gives 0.0045723–0.0051560 and 0.0039132–0.0043338. Jellison reports central values of 0.007 and 0.006. Using the original temperature coefficients and Eqs. 23–24 from 293 to 303 K still requires Jellison half-widths of at least 0.001646 and 0.001487 for overlap. The uncertainty of the temperature coefficient was not propagated. The Jellison transcription omits its experimental errors, so statistical inconsistency between the experiments cannot be concluded from these points alone. The original engineering tolerances remain unmet. The Studio and both exported programs display this extra comparison only for numerically unchanged, source-identified tables. [ISFH experimental data](https://isfh.de/en/datensaetze) · [Schinke et al.](https://doi.org/10.1063/1.4923379) · [Jellison](https://doi.org/10.1016/0925-3467(92)90015-F) · [Five wavelength comparisons](verification/silicon-experimental-uncertainty.json)

The desktop and 390-pixel Studio comparison displays all five source-specific experimental intervals. The downloaded Python program and executed Jupyter notebook independently reproduce the entire GUI calculation, including temperature sensitivity, with identical numerical JSON. [Studio and portable verification](verification/silicon-uncertainty-studio.json)

### Published limits for both silicon measurements

Jellison Table 1 reports ±0.001 in extinction at 810 and 830 nm. The Schinke 295 K and Jellison intervals remain separated by 0.000844 and 0.000666 in k. A conditional 293–303 K temperature envelope still leaves gaps of 0.000646 and 0.000487. The intervals overlap at 820 and 840 nm. At 800 nm the source used earlier absorption data to calibrate its native oxide correction, so this point is excluded from the independent count. Two of four independent wavelength intervals overlap. The reported confidence conventions differ. These results support keeping source-specific material models and maintaining the failed engineering transfer criterion for these data. [Interval arithmetic and independent controls](verification/silicon-paired-error-limits.json) · [Jellison Table 1 transcription and methods](https://optmat.readthedocs.io/en/latest/generated/sources/jellison_1992.html) · [Original measurement](https://doi.org/10.1016/0925-3467%2892%2990015-F)

### Native oxide sensitivity at 810 and 830 nm

Schinke's 800–840 nm values are a weighted Tauc fit to ellipsometry and reflectance/transmittance data. Jellison inferred the substrate index using an oxide model calibrated over 765–805 nm. In Studio, expand **Published experimental uncertainty → Native oxide sensitivity** to see how the inferred index changes for the five shared wavelengths. The calculation holds the ellipsometric ratio reconstructed from the published central index fixed. The original instrument readings are unavailable. [Schinke, section III.A](https://doi.org/10.1063/1.4923379) · [Jellison, Eq. 4 and Table 1](https://doi.org/10.1016/0925-3467(92)90015-F)

Simultaneously scanning the reported ±0.02 nm oxide thickness and ±0.02° incidence angle gave extinction ranges of **0.0058055–0.0081883 at 810 nm** and **0.0048412–0.0071528 at 830 nm**. Both lie above the independent conditional 293–303 K upper bounds. At fixed 67.24°, oxide shifts of **+0.0290 and +0.0270 nm**, respectively, reach those upper bounds. Reaching the central 295 K values requires +0.0376 and +0.0341 nm. This tests the stated geometry limits as one possible cause. Adding the shifts to Jellison's published uncertainties would double-count part of the propagation. The offline Python and notebook implement the same inversion used by Studio. The independent check solves the four electromagnetic boundary conditions and the two-variable inverse problem at 81 angle–thickness pairs for each wavelength. [Registered calculation](verification/silicon-oxide-sensitivity-protocol.json) · [Independent results](verification/silicon-oxide-sensitivity.json)

### Choosing the Jellison silicon specimen

In **Measured optical constants**, select **Jellison · n-type Si (100), room temperature** to fit the 21 published samples from 740 to 840 nm. The measurement reports room temperature without a numerical value. The separate comparison defaults to the Schinke 295 K measurements. Both the specimen and its transcription checksum travel with an exported project.

The fixed and refined two-pole fits both miss the original held-out extinction limits. The refined fit has maximum |Δn| 0.00302, |Δk| 0.000910 and relative extinction error 17.14% over seven held-out wavelengths. Studio requires explicit exploratory use before creating a simulation from either fit. A real Meep calculation of a 350 nm film resolved nine samples between 760 and 830 nm. Its largest power discrepancy against the transfer matrix built from the original optical table was 0.01322. Against a transfer matrix using the identical fitted poles, the discrepancy was 0.00422. These are simulated slab powers. The independent silicon absorption discrepancy remains open. Python and Jupyter reproduced the saved fit. [Measured runs, original sources and numerical limits](verification/silicon-source-fit.json) · [Registration](verification/silicon-source-fit-protocol.json)

### Transfer to a separate 295 K absorption curve

We froze six predictions before scoring the [ISFH series](https://isfh.de/en/datensaetze) at 745–825 nm in 10 nm steps. These nine published points may be correlated. The target supplied no fit inputs. A pass requires both |Δk| ≤ 0.0005 and relative error ≤ 15%. The final column varies the target over its expanded uncertainty while holding the prediction fixed.

| Calibration and model | Max absolute error | Max relative | Central passes | Across interval |
| --- | ---: | ---: | ---: | ---: |
| Wang 295 K, square root of absorption vs inverse wavelength | 0.000206 | 2.61% | 9 | 4 |
| Wang, linear k | 0.000184 | 3.93% | 9 | 3 |
| Green 300 K, fixed poles | 0.000286 | 4.58% | 9 | 4 |
| Green, refined poles | 0.000191 | 3.27% | 9 | 4 |
| Green, linear k | 0.000187 | 3.30% | 9 | 3 |
| Jellison, original refined fit | 0.001478 | 34.36% | 4 | 0 |

Allowing all training and target uncertainty endpoints simultaneously leaves zero robust passes for both Wang models. This is a sensitivity bound. The separate 835 nm check includes the 110 µm wafer at 840 nm. All except Jellison passed there centrally and across the target interval. We used only extinction from Wang and the Green compilation at 300 K without temperature correction. Neither comparison validates the original Jellison specimen or alters Studio eligibility.

**Specimen correction.** The original nine predictions used Wang inputs through 830 nm, historically labelled `single_wafer`. [Wang et al.](https://doi.org/10.1007/s10765-013-1414-2) §2.3 describes the thick wafer beyond 830 nm. The discussion of Fig. 5 links the drop at 830 nm to a change in thickness. At that wavelength the reported 5% thickness and 3% transmission uncertainties alone require at least 5.85% combined uncertainty in absorption for the 14.3 µm wafer, above Table 1's rounded upper limit of 5.55%. The 110 µm wafer remains possible. The specimen is unresolved.

In Eqs. 2–6, write z = αd for the optical depth and q = R² exp(−2z) for the round-trip intensity factor. The magnitude of the relative transmission sensitivity of α is (1−q)/[z(1+q)]. The [check](https://github.com/srinjoyganguly/IsoPhotonIX/blob/a5c5df7fcab56beeea4248ebc29a4d8fcbaa9a9c/scripts/wafer_si30.py) bounds it from below even with thickness varied by ±5%, half a last place on α and interface reflectivity from 0 to 0.37. It drops the nonnegative Type A and reflectivity variance terms. The result depends on the paper's error model.

[Retesting](https://github.com/srinjoyganguly/IsoPhotonIX/blob/a5c5df7fcab56beeea4248ebc29a4d8fcbaa9a9c/docs/verification/wafer-si30-protocol.json) with Wang inputs only through 820 nm gives eight bracketed ISFH midpoints at 745–815 nm. Both models pass 8/8 centrally, 2/8 across target uncertainty and 0/8 when varying training and target together. The largest change in predicted k is 0.0000713 for the square-root fit and zero for linear interpolation. [Numerical results](https://github.com/srinjoyganguly/IsoPhotonIX/blob/a5c5df7fcab56beeea4248ebc29a4d8fcbaa9a9c/docs/verification/wafer-si30.json.gz)

[Registered split](verification/silicon-midpoints-protocol.json) · [Frozen predictions](verification/silicon-midpoints-forecast.json.gz) · [All decisions](verification/silicon-midpoints.json.gz)
