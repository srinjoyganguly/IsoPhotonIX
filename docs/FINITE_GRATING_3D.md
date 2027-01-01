# Finite-width 3D grating measurements

The FDTDX study launches a tilted beam or a step-index fiber mode into a finite silicon grating. A separate reference measures the incident downward power through a horizontal plane below the source. In the device run, the six recorded E/H components on the silicon guide cross section are projected onto its backward quasi-TE fundamental mode at each wavelength. Dividing that modal power by the measured incident power gives the coupling fraction. The grating teeth, taper, beam and devices have finite transverse extent.

## Geometries and external observables

| Preset | Local measurement | External reference |
| --- | --- | --- |
| Compact | A 3 µm-wide, eight-tooth grating and 3 µm taper illuminated with a 1.5 µm waist. The narrow control reduces the teeth and residual silicon film to 2 µm, keeping the computational domain, guide, beam and aperture fixed. | This is a workbench test of transverse geometry. |
| Tidy3D | Straight 10.8 µm-wide teeth, 620 nm period, 80% fill, 260 nm silicon with a 160 nm etch. The 50 µm linear taper connects to a 500 nm output guide. The residual 100 nm silicon film extends laterally past the finite teeth in the published 3D notebook. The wafer has a 2 µm buried oxide and a top oxide ending at z = 0.68 µm. An air-side, y-polarized 5.4 µm-waist beam hits at 14.5°. | The published **3D** Gaussian-to-TE0 plot gives approximately −4.20 dB (38.02%) at 1550 nm. The paper's 56.23% belongs to its earlier **2D** sweep. The local program uses a uniform mesh and a tilted paraxial surface source. [Tidy3D notebook](https://www.flexcompute.com/tidy3d/examples/notebooks/GratingCoupler/) |
| Lumerical | A 25 µm-radius sector, 15 µm aperture and a nonlinear taper join a 500 nm guide. The 38 designed radial periods have 671.3 nm pitch, 39.92% duty cycle and a 100 nm etch into 220 nm silicon. The computation clips the complete geometry to the filed nominal FDTD domain, including its x maximum at 16 µm. The 9 µm step-index fiber core and 50 µm cladding are tilted by 10°. The top oxide and buried oxide are 0.70 and 1.00 µm. | The supplied native 50-bin S-parameter file gives `abs(S21)² = 0.40027` at 1550 nm after interpolation in wavelength. Local excitation uses the weak-guidance LP01 transverse mode. The impressed sheet uses its single propagation index for the tilt phase and H/E impedance. A source-only native FDTDX check preserved the stepped 3D material and measured a maximum relative impedance error of 2.1 × 10⁻⁷ at the 1550 nm LP01 index of 1.440997. The time-domain fields evolve on the actual tilted 3D core/cladding grid. Silicon and oxide use the project's real 1550 nm Palik permittivities throughout the comparison band. Lumerical uses its own vector fiber mode, material fit and nonuniform mesh. [Lumerical project](https://optics.ansys.com/hc/en-us/articles/360042305334-Grating-coupler) |

The reference extraction reads only the publicly downloaded input files. The receipt includes vendor file/plot digests, five calibrated plot samples, the numerical S-matrix values, layer limits and actual fiber/guide port centers. The original projects and images are omitted from the distribution. [Reference measurements](verification/v012-grating-commercial-references.json) · [Extraction program](../scripts/reference_finite_grating.py).

The full Tidy3D reference used 788 × 168 × 74 cells on the RTX 3080 Ti Laptop GPU. At 1550 nm the measured incident angular centroid was −14.50059°, and upward contamination in the nominally downward beam was 7.75 × 10⁻⁵ of incident power. [Independent source measurement](verification/v012-grating3d-tidy3d-source.json).

A separate local full-vector Tidy3D mode solve also checked the Lumerical fiber cross section. At 12 cells/µm its modal index differs from the scalar LP01 value by −1.17 × 10⁻⁵, and the squared Ey-profile overlap is 0.999981. Two independent modal resolutions are recorded. [Fiber-mode control](verification/v012-grating-fiber-mode-reference.json) · [Local mode program](../scripts/validate_grating_fiber_mode.py).

## Fields, convergence and directions

- The uniform grid samples the straight finite ridges using fractional horizontal/vertical cell coverage. The curved Ansys sectors use 4 × 4 lateral subsamples and fractional vertical coverage. Component permittivities are averaged to the electric Yee locations. These approximations require mesh checks, particularly for the roughly 100 nm etched features. The incident reference uses the actual truncated numerical aperture, which can differ from a full-space analytical beam normalization.
- The archived upper-plane and output-guide phasors each contain Ex, Ey, Ez, Hx, Hy and Hz. The application preview shows the real Ey component on an x–z plane near y = 0, at 1550 nm. Coordinate axes, material slices, sampled modes, native source fields and stage hashes accompany the numerical arrays.
- The final worker samples electromagnetic energy every 4 fs. It requires two consecutive 60 fs observation windows after the pulse with a tail-to-peak energy ratio below 10⁻⁴ and a maximum relative change of the measured spectrum below 0.002. Each accepted wavelength also requires incident power above 1% of the maximum and guided power between zero and 102% of incident power. Mesh change and agreement with external data require separate evaluation.
- In the free-space cases, complex subtraction removes the incident reference before separating upward TE/TM plane waves on the finite air aperture. The archive contains the two-dimensional angular spectrum, its spatial-frequency axes and eight polar bins between 0° and 80°. These are aperture-dependent estimates of reflected power. Lateral rays beyond the collection aperture and grazing bins are excluded. The polished-fiber case instead projects the scattered field onto the time reversal of the incoming fiber field on the same horizontal plane.
- A 12 cells/µm exploratory compact run measured 18.28% at 1550 nm using the preliminary endpoint energy check. Its five-sample power fractions were 12.64%, 16.01%, 18.28%, 21.89% and 20.58%. The vendor-sized devices and the final interval-max qualification are tracked separately.

## Reproduce locally

With a managed NVIDIA FDTDX worker and the installed workbench command:

```bash
isophotonix calibrate grating-3d --solver fdtdx --device gpu --geometry-3d compact --resolution 12 --output compact-run
isophotonix calibrate grating-3d --solver fdtdx --device gpu --geometry-3d tidy3d --resolution 12 --output tidy3d-run
isophotonix calibrate grating-3d --solver fdtdx --device gpu --geometry-3d lumerical --resolution 12 --output lumerical-run
```

Use separate new result directories. The program export includes the solver sources, native environment lock, settings, Python launcher and notebook. The direct numerical worker also supports a persistent `--checkpoint` directory. Reference and device acquisition use separate native CUDA processes, and only complete hash-verified stages are reused.

**Guided-input angular radiation.** Select `compact-radiation` to launch the fundamental quasi-TE mode down the strip. A straight strip measures the incident guided amplitude and the launch background. A third native empty-domain run supplies the receiving Gaussian basis on the same air aperture. The device reports TE-guide-to-Gaussian efficiency, reflected guided power, upper-aperture flux and polar-angle bins. Comparison with the same compact device driven by the Gaussian checks reciprocity across independent acquisitions.

New checkpoints bind each native acquisition to solver, SciPy, JAX, numerical source and actual CUDA device/driver. The device tag is salted per local cache. The native solver and coordinator compare the selected device before reusing a completed stage. [FDTDX phasor detector](https://fdtdx.readthedocs.io/en/latest/api/fdtdx.PhasorDetector.html) · [FDTDX guided source](https://fdtdx.readthedocs.io/en/stable/api/fdtdx.ModePlaneSource.html).

## Measured finite-width results

| Geometry | IsoPhotonIX at 1550 nm | Comparison |
| --- | ---: | --- |
| Tidy3D uniform grating, 12 cells/µm | 35.2994% Gaussian to guide | Published 3D curve 38.0189%. The five-wavelength mean absolute difference is 2.5773 percentage points. |
| Tidy3D uniform grating, 14 cells/µm | 35.6659% Gaussian to guide | Published 3D curve 38.0189%. The five-wavelength mean absolute difference is 2.9480 percentage points. |
| Lumerical curved grating, 12 cells/µm | 22.2103% fiber to guide | Published S21 file 40.0266%. The five-wavelength mean absolute difference is 16.2332 percentage points. |
| Lumerical curved grating, 14 cells/µm | 24.9083% fiber to guide | Published S21 file 40.0266%. The five-wavelength mean absolute difference is 16.1391 percentage points. |
| Compact, 12 cells/µm | 18.2758% Gaussian to guide | Narrow teeth at identical source and domain give 17.5538%. |
| Compact, 16 cells/µm | 22.5344% Gaussian to guide | The finer mesh changes the nominal coupling by 4.2586 points. |
| Compact with the guide excited, 12 cells/µm | 21.1016% guide to Gaussian | The upward finite-aperture estimate is 36.8530%. Reversing the excitation changes the nominal Gaussian transfer by 2.8258 points and by up to 3.2303 points over the five wavelengths. |

The Tidy3D matched-geometry comparison uses 1500, 1525, 1550, 1575 and 1600 nm. At 12 cells/µm, workbench minus the digitized vendor powers are −2.3055, −5.5363, −2.7195, −0.6401 and −1.6852 percentage points respectively. At 14 cells/µm the differences are −2.1391, −5.2896, −2.3531, +2.8874 and +2.0711 points. All five samples passed the incident support and finite-window checks on both meshes. [Tidy3D 12-cell report](verification/v012-grating3d-tidy3d-r12.json) · [12-cell fields and modes](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v012-grating3d-tidy3d-r12-arrays.npz) · [Tidy3D 14-cell report](verification/v012-grating3d-tidy3d-r14.json) · [14-cell fields and modes](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v012-grating3d-tidy3d-r14-arrays.npz) · [Compact mesh, width and reciprocity](verification/v012-grating3d-controls.json) · [Guided angular spectrum](verification/v012-grating3d-compact-radiation-r12.json).

The Lumerical fiber’s original source pair failed the strict equality check. Its two solver-generated profiles had a fitted global amplitude ratio of 1.00000016 and sub-10⁻⁷ residual shape differences. Those data are retained as a rejected diagnostic. The revised source uses a fixed LP01 amplitude and saves both temporal offset arrays. Independent new reference/device acquisitions produced identical E/H source and time-offset hashes. All five bins passed the numerical checks. The local coupling fractions at 1500–1600 nm were 31.65%, 31.90%, 22.21%, 11.21% and 3.88%. At 1550 nm, the separate reciprocal-fiber reflection measurement gives 0.2454% against 0.4187% in the vendor S11 file. At the output guide, 98.17% of the local transverse electric modal intensity was Ey and approximately 0.0001% of total electric-mode intensity fell in the aperture’s two-cell edge strip. The substantial transfer-spectrum mismatch survives the source correction. [Qualified Lumerical device](verification/v012-grating3d-lumerical-r12.json) · [Native fields, source delays and modes](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v012-grating3d-lumerical-r12-arrays.npz). [Rejected input check](verification/v012-grating-lumerical-rejected-source-pair.json).

On the Lumerical design, a separate one-dimensional TE calculation screened the vertical-grid sensitivity of the 220 nm ridge and 120 nm residual film. Using the 12-cell Yee sampling and time step, its first-order phase-matching wavelength is 1522.72 nm, compared with 1543.47 nm for continuous symmetric slabs. At 16 cells/µm it becomes 1529.73 nm and at 96 cells/µm 1542.75 nm. The coarse vertical mesh can shift phase matching toward shorter wavelengths. This reduced calculation leaves out the curved tooth scattering, finite substrate, taper and fiber overlap. The full 3D coupling measurements remain the efficiency reference. The strongest of the five measured 12-cell device samples is at 1525 nm, while the vendor data peak at 1557.62 nm. [Independent slab screening](verification/v012-grating-lumerical-phase-screen.json) · [Screening program](../scripts/grating_phase_matching.py).

## GPU mesh admission

On the 16 GB RTX 3080 Ti Laptop GPU, the numerical preflight observed 12,140 MiB free. The 12-cell timestep memory planning used both an actual GPU step and a separate compile against abstract GPU array shapes. After reserving 20% and 1 GiB above the conservative estimate, the 14-cell device budgets are 9,721 MiB for Lumerical and 9,161 MiB for Tidy3D. The corresponding 16-cell budgets are 14,396 and 13,390 MiB. Both vendor geometries were admitted at 14 cells/µm, with live free-memory enforcement before every native stage. The nonabsorbing shape, PML, optical source and monitor definitions are retained; the physical planes are snapped to each mesh. [Admission record](verification/v012-grating-memory-budget.json) · [Compiler and allocation probe](../scripts/plan_grating_memory.py) · [Budget calculation](../scripts/grating_memory_budget.py).


The matched Lumerical mesh change from 12 to 14 cells/µm increased the 1550 nm transfer by 2.6980 percentage points. The five local transfer fractions at 14 cells/µm were 33.68%, 34.60%, 24.91%, 12.99% and 4.59%. Both meshes still have their strongest sampled response at 1525 nm. [Finer Lumerical report](verification/v012-grating3d-lumerical-r14.json) · [Finer recorded fields](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v012-grating3d-lumerical-r14-arrays.npz).

For Tidy3D, the same refinement increased the 1550 nm transfer by 0.3664 percentage points. The largest mesh change was 3.7563 points at 1600 nm. The mean absolute difference across the five vendor samples increased from 2.5773 to 2.9480 points. Further convergence across the band remains open for both geometries. The export manifest identifies the Python and notebook bundles for both measured 14-cell examples, with their original numerical source, reference inputs and field-array hashes. [Mesh comparison](verification/v012-grating3d-vendor-mesh.json) · [Verified export manifest](verification/v012-grating3d-example-exports.json).

For the first Tidy3D 14-cell pair, the native source amplitudes differed at float32 rounding level despite byte-identical Yee time delays and matching hardware. That pair failed the source gate. The recorded incident angular centroid was −14.50056° at 1550 nm. The replacement air-side source prescribes the same projected, sampled unit-energy Gaussian using deterministic amplitude arithmetic and retains the native phase delays. Relative E/H differences between the prescribed and original sources are below 1.9 × 10⁻⁷. The independent new reference retained the original time offsets and its measured 1550 nm propagation angle changed by +2.45 × 10⁻⁸ degrees. The new device and reference source fields and delays matched byte for byte. [Corrected native source measurement](verification/v012-grating3d-tidy-fixed-source.json) · [Rejected source diagnostic](verification/v012-grating-tidy-rejected-source-pair.json) · [Source comparison program](../scripts/compare_grating_launch_profiles.py).

## Isolating dispersion along the straight taper

The [registered test](verification/finite-fiber-taper-axial-protocol.json) changes only the longitudinal grid inside the 50 µm straight taper, between x = −49.591 and −9.462 µm. A graded 40 nm cap adds 508 cells along x. The 20 nm tooth and transverse mesh, beam, monitor planes, material model, time step and exterior x nodes stay fixed. Fresh reference and device runs use 1,811 × 92 × 123 cells each with mirror symmetry in y.

[Measured complex coefficients, timing and checks](verification/finite-fiber-taper-axial.json) · [Original 20 nm result](verification/finite-fiber-metric-tidy3d-20nm.json)

**The grid change explains most of the phase shift.** The model predicted the signed change in S21 phase at fixed planes, before the new run. All five wrapped residuals fell below 0.051 rad. RMS residual was 0.0472 rad versus 1.9504 rad for a zero-change prediction. The diagnostic passes its 0.35 rad and RMS limits. The table uses uncorrected fields. Positive power errors mean excess coupled power relative to the digitized Tidy3D curve.

| nm | Original power % | Refined power % | Tidy3D % | Error, pp | Phase change, rad | Prediction, rad | abs(ΔS11) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1500 | 10.188 | 9.645 | 7.110 | +2.534 | +0.0134 | −0.0375 | 0.00160 |
| 1525 | 28.638 | 27.376 | 25.905 | +1.471 | +1.2467 | +1.1982 | 0.01248 |
| 1550 | 38.111 | 36.578 | 38.019 | −1.441 | +2.3819 | +2.3332 | 0.00690 |
| 1575 | 27.053 | 25.960 | 27.448 | −1.488 | −2.8592 | −2.9057 | 0.01082 |
| 1600 | 12.757 | 12.274 | 12.128 | +0.146 | −1.9022 | −1.9433 | 0.00542 |

**Spatial convergence remains open.** All five time and aperture checks passed. Four points now agree within 2 percentage points (pp) of Tidy3D, up from three, yet mean absolute error grew from 1.385 to 1.416 pp. Only two points meet the 1 pp intermesh limit, one meets the 0.1 rad guide criterion and one meets the 0.005 complex return limit. Three of four eligible return phases pass 0.1 rad. At 1600 nm the original return magnitude of 0.016 falls below the 0.02 floor. The vendor plot supplies guide power only.

Both meshes place the largest guide increment at 840–960 fs and the late return at 1560–1680 fs. The peak late increment relative to the quiet-window median fell from 67.83 to 11.52. The 120 fs bins cannot resolve the predicted −55.5 fs delay change. This test cannot locate the source of the late return.

### Replay

Use the repository checkout and the existing JAX/CUDA environment with the pinned FDTDX 0.6.3 overlay. The local baseline requires both 20 nm native field archives and receipts under `full-exact` and the corresponding `portable-execution/tidy3d-20/spectrum.json`. These large inputs stay outside Git. From the project root, run

```bash
base=datasets/finite-fiber-qualification/rectilinear
export PYTHONPATH="$PWD/$base/sdk:$PWD/src"
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
JAX_PLATFORMS=cpu python -m scripts.check_metric_taper_refinement \
  --original-native "$base/full-exact/tidy3d-mirror-y-20nm-device-run-gpu.json" \
  --output "$base/taper-x-preflight.json"
JAX_PLATFORMS=cuda,cpu python -m scripts.run_metric_taper_refinement \
  --baseline "$base" --data "$base" --preflight "$base/taper-x-preflight.json" \
  --output "$base/taper-interior-40nm/observations.json"
```

Each GPU worker takes the local lock and checks hardware placement. Matching completed stages are reused. For archives produced by an earlier worker revision, use the analysis-only option below. For a new GPU acquisition, set `--data` to a fresh local directory and place the output under its `taper-interior-40nm` subdirectory. To re-reduce both pairs of existing E/H archives, append `--analysis-only` to the last command, choose a distinct output file and use `JAX_PLATFORMS=cpu`. To inspect the arithmetic directly from Git without a GPU or raw archives, run `python -m unittest discover -s tests -p test_metric_taper_refinement.py`.

## Testing a predicted return on a withheld grid

The [new test](verification/finite-fiber-axial35-protocol.json) keeps the later 16 nm vertical sampling band through the 160 nm etch. The older 40 nm case above used a different vertical grid. On this common band, the [40 and 30 nm results](verification/finite-fiber-axial30.json.gz) determine two complex constants per wavelength. If a prompt reflection interferes with light travelling down and back through the taper, the return should be a + b exp(2iφ), where φ is the signed one-way phase change predicted from the actual Yee grid. We [froze the prediction](verification/finite-fiber-axial35-forecast.json) before acquiring the 35 nm reference and device fields. No measured phase was corrected.

**The return model passed at the withheld pitch.** All five absolute complex errors were ≤0.003463 against 0.005. Their RMS was 0.002276, compared with 0.004770 for one transit, 0.006991 for interpolation in squared pitch and 0.007098 or 0.010070 for retaining 30 or 40 nm. This supports the two-transit dependence at one new pitch. It cannot locate the reflection. The local modal solver also warned that it did not apply subpixel averaging.

| Wavelength (nm) | 35 nm guide power (%) | Error vs Tidy3D (pp) | Guide phase 40→35 (rad) | Guide phase 35→30 (rad) | Predicted return error at 35 nm |
|---:|---:|---:|---:|---:|---:|
| 1500 | 9.645 | +2.535 | −1.1258 | −0.9540 | 0.001236 |
| 1525 | 27.354 | +1.449 | −1.0608 | −0.8937 | 0.003303 |
| 1550 | 36.506 | −1.513 | −0.9980 | −0.8390 | 0.003462 |
| 1575 | 26.011 | −1.437 | −0.9415 | −0.7907 | 0.000896 |
| 1600 | 12.417 | +0.289 | −0.8817 | −0.7561 | 0.000825 |

**The meshes still disagree.** Both adjacent comparisons pass all five 1 pp guide-power checks and fail all five 0.10 rad phase checks. Both the native and common 20 nm projections follow the predicted phase changes to 0.00834 rad. Each pair meets the raw 0.005 complex reflection tolerance only at 1500 and 1600 nm. Return phases pass 3/4 then 4/4, with 1600 nm below the amplitude floor. Against the digitised Tidy3D power, 4/5 points pass ±2 pp nominally. Only 1525, 1575 and 1600 nm pass throughout the ±0.08 dB digitisation interval.

[Signed spectra, clocks, masks and budgets](verification/finite-fiber-axial35.json.gz) cover 22,310,000 cells, 16,667 reference and 70,000 device steps of 36 as. To review retained data in the pinned grating environment use `python -m scripts.review_metric_axial35 "$base" result.json.gz` with a new output path. The stage wall clock after a restart covers the last process. CUDA events and synchronised times include all completed windows.

## Redistributing the fine cells

A large guide phase change across taper meshes complicates comparisons of weak returns. We therefore changed where the fine cells lie while matching the predicted integrated phase to leading order. In the [split taper](verification/finite-fiber-split-protocol.json) the first 482 original intervals at the narrow end (19.2743 µm) receive nominal 30 nm spacing. The rest keep the original 40 nm grid. Grading and integer counts leave a [predicted difference](verification/finite-fiber-split-forecast.json) of +0.02173 to +0.02676 rad from the uniform refinement labelled 35 nm.

[All five comparisons](verification/finite-fiber-split.json.gz) with that reference pass the registered power, guide phase and complex return gates. The four eligible return phases pass. The 1600 nm return is below the 0.02 amplitude floor for phase. Signed E/H reconstruction using a separate Fourier sum agreed to 1.28 × 10⁻¹⁴ in the complex coefficients.

| nm | Split power (%) | Split minus 35 (pp) | Guide phase change (rad) | Absolute complex return change | Split minus Tidy3D (pp) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1500 | 9.675 | +0.0293 | +0.02866 | 0.000528 | +2.564 |
| 1525 | 27.351 | −0.0026 | +0.02718 | 0.003243 | +1.447 |
| 1550 | 36.675 | +0.1693 | +0.02712 | 0.003687 | −1.344 |
| 1575 | 26.097 | +0.0860 | +0.02307 | 0.000522 | −1.351 |
| 1600 | 12.439 | +0.0216 | +0.02449 | 0.000616 | +0.311 |

This tests sensitivity to where the cells are placed. Both adjacent comparisons with the endpoint grids still fail all five guide-phase checks. Only 4/5 powers pass the nominal Tidy3D comparison and 3/5 pass throughout ±0.08 dB. Even the low end of the 1500 nm error is +2.432 pp against a 2 pp limit.

**The two-transit prediction fails at 1525 nm.** The absolute error is 0.00509107 against 0.005. A retrospective check at 2280 and 2400 fs gives 0.00508956 and 0.00509115 with the same reference. The two-transit RMS is 0.002585 versus 0.003623 for one transit, which passes all five individual limits. Keeping the 35 nm return unchanged gives lower RMS (0.002238) for this nearby phase. [Changing the calibration pair](verification/finite-fiber-return-pairs.md) leaves both laws short of full support.

The RTX 3080 Ti Laptop GPU evolved 22,666,500 cells, 36 as per step. Reference/device lengths were 16,667/70,000 steps. CUDA-event times were 353.660/1,422.251 s. Three device batches took 702.25, 589.64 and 527.79 s, including overhead and the telemetry delay. The reference took 405.50 s. Observed board maxima were 5,312/7,505 MiB. At the second pause a blocked memory query was terminated after the field checkpoint. Its thread stopped sampling. The worker closed with 188 samples including the final independent reading. All three batch records are present, but the true peak and the duration of the gap are unknown.

For read-only replay use the original grating environment and records. From the checkout add the dedicated split-study directory ahead of the existing FDTDX 0.6.3 overlay. Use a fresh output name. Recompute the uniform record first with its original dispatcher.

```sh
base=datasets/finite-fiber-qualification/rectilinear
export PYTHONSAFEPATH=1 CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu
export PYTHONPATH="$PWD/$base/sdk:$PWD/src:$PWD"
python -m scripts.review_metric_axial35 "$base" uniform.gz
export PYTHONPATH="$PWD/scripts/split_taper:$PYTHONPATH"
python -m scripts.review_metric_split "$base" uniform.gz split.gz
```

## Refining the other end of the taper

The split test changed only the 482 intervals near the narrow guide. We now refine the other 418 intervals and leave the near end coarse. This [fourth calculation](verification/taper-far01-score.json.gz) tests whether the two refinements act independently and whether a late returning field accounts for their interaction. We fixed the [models and errors](verification/taper-far01.md) before solving. All five signed returns were eligible. Errors below are absolute differences between complex coefficients in the same phase convention.

| Wavelength (nm) | New minus split power (pp) | Guide phase (rad) | Return change | Two-transit prediction error | New minus Tidy3D (pp) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1500 | −0.03994 | +0.11855 | 0.001130 | 0.001683 | +2.524 |
| 1525 | −0.05024 | +0.10999 | 0.004031 | 0.002846 | +1.396 |
| 1550 | −0.05238 | +0.10077 | 0.005440 | 0.003367 | −1.396 |
| 1575 | −0.13747 | +0.09536 | 0.000516 | 0.002424 | −1.488 |
| 1600 | −0.12030 | +0.08807 | 0.000987 | 0.001336 | +0.191 |

The raw power passed all 20 comparisons with the split and the three uniform controls on both readout grids (1 pp limit). Against the split, only the final two wavelengths meet both the raw 0.10 rad phase and 0.005 return criteria. Against uniform 35 nm all five guide phases differ by more than 0.10 rad. The calculated dispersion change predicts the signed guide phases within 0.10 rad throughout. The uncorrected phase remains the convergence test.

Simply adding the two mesh changes predicted none of the five final reflections within 0.005. At each of 1080, 1200 and 1320 fs, the early contributions alone were consistent with additivity at all five wavelengths. Including the measured late increment from the coarse mesh reduced the final RMS error from 0.013317 to 0.003463–0.003549. It still missed 1525 nm at every cut (0.006385–0.006713). The original two-transit law passed 5/5 with RMS 0.002447, better than the late-increment prediction. Its earlier failure on the near-only split stands.

At 1500 nm the entire reading interval remains 2.392–2.654 pp above Tidy3D. Four of five powers pass at the nominal reading and three pass throughout ±0.08 dB. Next compare the [two illumination radii](verification/span01.md) at a common width and power normalisation.

The RTX 3080 Ti Laptop GPU ran 22,425,000 cells at 36 as per step. The 16,667-step reference and 70,000-step device recorded 388.134 and 1,507.878 s of CUDA events respectively. The device resumed from verified checkpoints at 26,667 and 46,667 steps. Its last 722.07 s wall interval covers only the final batch. Long gaps in WSL board sampling and deliberate cooling pauses preclude a throughput comparison. From the checkout, set the same CPU replay environment as above, replacing `scripts/split_taper` with `scripts/far01`. Run `python -m scripts.review_far01 "$base" far.gz` with the original local records and a new output path.

## Changing only the vertical sampling through the etch

The [registered comparison](verification/finite-fiber-etch-z-protocol.json) keeps the 160 nm etch and 100 nm residual slab. Both runs use the same refined taper grid in x. Only the layer from z = 100 to 260 nm changes, from eight 20 nm cells to ten 16 nm cells. This tensor-product mesh also resamples the same heights in the strip and taper. The experiment therefore measures sensitivity to vertical discretization across the chip. It cannot attribute a change to the grating teeth alone.

The prior 39.6473 attosecond step would need a Courant factor of 1.05491 on the new grid. We reran the 20 nm control at the same safe 36 attoseconds as the candidate. Both incident and device measurements end at 600.012 and 1920.024 fs, respectively. The earlier axial reference and device ended 0.010 and 0.015 fs later, so the time-only comparison includes this sampling difference.

[Native complex coefficients, masks, receiver checks and measured GPU clocks](verification/finite-fiber-etch-z.json) · [Earlier axial result](verification/finite-fiber-taper-axial.json)

**All five wavelengths meet the vertical mesh limits.** The largest native changes are 0.03257 percentage points (pp) in guide power, 0.02060 rad in guide phase, 0.0009023 in complex return amplitude and 0.00566 rad in return phase. Across both common-grid checks, the largest power shift is 0.10643 pp. At 1550 nm this small change reverses sign between the two projections (−0.10643 vs +0.02574 pp). Both results meet the 1 pp limit. The sign of the correction remains uncertain.

| nm | 20 nm power % | 16 nm power % | Tidy3D % | 16 nm error, pp | Native phase change, rad |
|---:|---:|---:|---:|---:|---:|
| 1500 | 9.6293 | 9.6427 | 7.1104 | +2.5324 | +0.01839 |
| 1525 | 27.3556 | 27.3440 | 25.9047 | +1.4393 | +0.01874 |
| 1550 | 36.5804 | 36.5478 | 38.0189 | −1.4712 | +0.01951 |
| 1575 | 25.9765 | 25.9746 | 27.4482 | −1.4736 | +0.02047 |
| 1600 | 12.2850 | 12.3170 | 12.1278 | +0.1891 | +0.02060 |

**The short-wavelength mismatch remains.** At 1500 nm the vertical change adds only 0.0134 pp. Both meshes meet the 2 pp Tidy3D limit at four of five wavelengths. Changing the time step alone moved power by at most 0.02016 pp. FDTDX 0.6.3 stores pulsed phasors as a sum over samples. Across time steps the raw incident E/H difference reached 10.137% in relative L2, falling to 0.2325% after weighting by the step duration and 0.00355% after normalization to measured incident power and phase.

The receiver plane stays at x = −50.465 µm. Its sampled height changes from 55 to 57 points. The independent reciprocal overlap check interpolates all six measured fields to the opposite grid and repeats the projection at the same physical aperture. Each direction holds one local SDK mode fixed. The joint mask requires both power and phase to pass on the native grids and on both common grids. Longitudinal Ex/Hx relative L2 uses the target norm after dividing each field by its own measured incident amplitude and input phase factor. No phase was fitted. Despite squared overlaps above 0.9998, the maximum measured Ex and Hx relative differences were 2.285% and 2.249%. The unetched-taper estimate of +0.02089 rad at 1550 nm covers one-way propagation only.

### Reproduce the vertical comparison

Use the CUDA environment and `base` exports above. This requires the original local `taper-interior-40nm` spectrum, stage receipts and two native E/H archives. Use a fresh `out` for fresh measurements. The final command can run independently on CPU after both GPU pairs complete.

```bash
out="$base/etch-z"
mkdir -p "$out"
JAX_PLATFORMS=cpu python -m scripts.check_metric_etch "$base" "$out/preflight.json"
JAX_PLATFORMS=cuda,cpu python -m scripts.run_metric_etch "$base" "$out"
JAX_PLATFORMS=cpu python -m scripts.reduce_metric_etch "$base" "$out" "$out/observations.json"
```

## How strongly can illumination alone change the comparison?

At 1500 nm the two measured Gaussian illuminations gave different complex transmissions on the same grating. Their difference tells us how the chip responded to the extra light near the sides. This supplies a second constraint on what the ideal incident beam could produce. We used only the propagating waves reconstructed from the finite air plane. Each constraint assumes the same linear, passive guide response and exact input and output coefficients.

With a 40 nm resampling pitch, no zero padding and normalisation by incident propagating power, one illumination allowed 4.37–16.57% guide power. Both together restrict it to **8.59–10.35%**. Across all eight analysis choices, the lowest admissible power ranges from 8.47 to 8.62%. Even the upper reading of the Tidy3D plot, 7.11% × 10^(0.08/10) ≈ 7.24%, is lower. The 2 percentage point tolerance still leaves overlap. Under these assumptions correcting the illumination alone cannot reproduce the centre of the plot at 1500 nm, but could bring the result inside tolerance.

At all five wavelengths each conditional interval allowed at least one value within tolerance throughout the ±0.08 dB reading range. Padding and resampling change an endpoint by more than 0.2 percentage points at 1525 and 1550 nm. No new field was propagated for this test. It cannot constrain energy outside the measured aperture or the difference between the numerical operators.

[Measured inputs and derivation](verification/launch-pair01.md) · [All 40 intervals, complex rows and checks](verification/launch-pair01.json.gz). Reproduce from the repository root with the two native references and device archives present using `python -m scripts.launch_pair01 /tmp/launch-pair.json.gz` in the FDTDX environment with Tidy3D 2.11.2.

## Does a larger beam explain the short-wavelength discrepancy?

We moved the side boundaries and then widened the source on the same [31,692,500-cell grid](verification/span01.md). Widening it improved the incident Gaussian match in 20/20 comparisons. It also increased the incident flux after accounting for the common field gain (0.993636). The last column tests whether this extra incident power alone explains the change in guide efficiency. It subtracts the predicted wide efficiency, holding guided amplitude fixed after removing that gain. Errors are in percentage points.

| nm | Fixed % | Wide % | Wide minus Tidy3D | Wide minus prediction |
|---:|---:|---:|---:|---:|
|1500|9.5881|9.3919|+2.2815|−0.00118|
|1525|27.3633|26.7982|+0.8935|−0.00851|
|1550|36.6519|35.9153|−2.1036|+0.00796|
|1575|26.0605|25.5292|−1.9190|−0.00245|
|1600|12.2127|11.9670|−0.1609|+0.00233|

[All five predictions](verification/span01-result.json.gz) pass 0.2 points. [Complex fields](verification/span01-fields.json.gz) still change. Guide phase moves by up to 0.00144 rad, complex return by 0.003224 and eligible return phase by 0.01165 rad. The nominal 2 point comparison drops from 4/5 to 3/5, and from 3/5 to 2/5 throughout the ±0.08 dB reading interval. The new miss at 1550 nm offsets part of the improvement at 1500 nm. The new source still truncates the beam along x.

The [passivity bound](verification/span01-bound.md) allows each complex transmission to change by 0.005. In [all eight analyses](verification/span01-bound.json.gz) at 1500 nm the ideal beam on this plane must deliver at least 8.420% to the guide, above even the upper reading of 7.243%. This excludes exact agreement under those assumptions. The allowed interval still overlaps the 2 point tolerance. Changing pitch or padding moves either exact endpoint by at most 0.01773 points.

Replay from the checkout in the CPU grating environment with `scripts/span01` first on PYTHONPATH. Set OUT to a new directory and QA to the original monitor logs. The last command checks the published result against the native records. The [first trial](verification/span01-restart.md) remains failed. The [history](verification/span01-history.json.gz) records the allocation failure, incomplete clock and unequal energy samples.

```sh
python -m scripts.review_span01 "$base" "$OUT/result.gz"
cmp "$OUT/result.gz" docs/verification/span01-result.json.gz
python -m scripts.audit_span01 "$base" "$QA" "$OUT/result.gz" "$OUT/history.gz"
python -m scripts.fields_span01 "$base" "$OUT/result.gz" "$OUT/fields.gz"
python -m scripts.span01_bound "$OUT/bound.gz"
```
