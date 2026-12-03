# IsoPhotonIX development status

## Straight-guide registration and phase comparison · 2 December 2026

Opened from clean local commit `d54196e` after rereading the current master specification and this status. WSL2 Ubuntu, Python 3.11.15, RTX 3080 Ti Laptop, compute capability 8.6, driver 621.47, 13,526 MiB initially free of 16,384. No GPU compute clients at entry. This increment tests a specific hypothesis from the ring study and brings the same phase-budget calculation into the product. The filed Lumerical port wavelength is 1.5483870967741937 µm; the Tidy3D material anchor is 1.55 µm. Use fixed geometry, real sampled fields, matching wavelength and mode, and the previous 0.10 rad half-ring phase budget. Keep failed or inconclusive measurements. The exact primary protocols precede the numerical results (commit `af600a8`).

**Overnight work window.** At 23:42 London the owner authorized 8–10 more hours. Use the existing checkout for successive verified increments and pause for a separate instruction after this window (3 December, 07:42–09:42 London). Current order is straight-guide phase acquisition and Studio analysis, a shared-project finite-height two-port workflow with real workers and replay, then the strongest independently testable open foundation/optical/layout increments. Keep acquisition, migration and packaging gates explicit.

**Measured straight controls.** The 36 new FDTDX/CUDA acquisitions cover three geometry/material treatments, 20 and 24 cells/µm, orthogonal orientations, and zero, quarter and half-cell transverse offsets. All 72 wavelength measurements qualified within their own extraction windows. In the 120 paired phase-budget comparisons, all 36 rotations pass; all 36 mesh comparisons and 40 of 48 positional comparisons fail 0.10 rad over πR. At 1550 nm the positional span is 0.829/0.832 rad for the Ansys guide and 1.005/0.692 rad for the fixed-index Tidy3D guide (coarse/fine). This isolates the sensitivity to core registration. It precludes a mesh-converged full-ring phase claim. [Native measurements and plane locations](docs/verification/straight-registration.json) · [120 replayable comparisons](docs/verification/straight-registration-comparison-input.json).

**Independent checks.** Four historical-registration controls reproduce archived phase indices within 7.57 × 10⁻⁶. An additional full original worker run gives byte-identical native arrays. Independent quadrature on all 72 measurements agrees within 4.45 × 10⁻¹⁶ in phase index. The discrete Yee propagation prediction using the fixed-source transverse solution has 0.000739 rad RMS error and 0.001432 rad maximum across those 72 controls; the uncorrected transverse index has 0.871 rad RMS. This is a secondary diagnostic proposed after the first primary measurements. The refined CPU MPB slab-control error is −0.000488 in index and the independently extrapolated Tidy3D slab error −0.000199. The original coarse slab/refinement failures remain in the receipts. At the exact filed port wavelength the Ansys file gives 1.932516, compared with 1.911121 from MPB and 1.911607 from the independent Tidy3D check using the filed materials. That difference remains unresolved. [Secondary discrete transfer test](docs/verification/straight-registration-dispersion.json) · [Historical placement replay](docs/verification/straight-registration-historical.json) · [Native data audit](docs/verification/straight-registration-replay.json) · [MPB refinement](docs/verification/straight-registration-mpb-fine.json) · [Tidy3D refinement](docs/verification/straight-registration-tidy-fine.json).

| NVIDIA workload | Acquisitions | CUDA event s | Synchronized stepping s | Compile s | Worker wall s |
|---|---:|---:|---:|---:|---:|
| Primary registration, 176,313,729,024 cell-steps | 36 | 328.832 | 339.242 | 42.707 | 781.973 |
| Matched historical placements | 4 | 42.796 | 44.166 | 4.593 | 91.451 |
| Historical worker replay | 1 | 30.681 | 31.667 | 1.131 | 43.659 |

**Studio, CLI and package.** The project Studies workspace compares measured guide indices over a specified length and tolerance. It accepts manual cases and signed-off files and exports inputs and CSV. Missing qualification stays inconclusive. Verified the real 120-pair table via browser and installed CLI, identical CSV and exact input round-trip, keyboard focus and mobile layout. Browser testing exposed loss of focus after Escape, which was corrected and retested. Package 0.14.0a2 was installed offline in a clean environment, upgraded over a1, and checked by rebuilding the wheel from its sdist; all 175 runtime members matched. Wheel SHA-256 42024e0f07eca78585f45628d33379441b78a345170aa98a8d112760ac56583c. Physics protocols are in af600a8, MPB/Tidy3D controls in ce3c035/c0d63b8, Studio/CLI in 16ec736, measured evidence in 8de9260. [Studio capture](frontend/evidence/propagation-comparison.png) · [User workflow](docs/PROJECT_FILE.md#compare-propagation).

**Storage and checkpoint verification.** Checkout and Git allocated bytes at entry were 6,377,119,744 and 895,496,192 (apparent 6,197,167,501 and 886,507,759). At the first checkpoint with two-port acquisitions already in progress they were 6,420,619,264 and 896,061,440 (apparent 6,239,927,912 and 886,881,361). Registration data use 1,740,800 allocated bytes. The 93 original saved runs remain at 1,094,045,696 allocated bytes. Solver environment, shared caches and previous projects were preserved. After verifying the candidate artifacts against the managed wheel/SDist, 17,432,576 allocated bytes of A2-only packaging, test and round-trip staging were removed. Obsolete frontend names were checked against the retained wheel before retirement. The temporary A2 service was stopped. Staging for the actively tested A3 build is accounted separately until its verification finishes. Working tree controller tests including project modal changes at this point: 412 run, 371 passed and 41 environment-dependent skips. No remote publication. The next scientific test is differential 90° and 270° bend propagation with matching local transitions and phase gauges.


## Ring substructure calibration · 2 December 2026

Opened on clean commit `5339581` in the physical WSL2 checkout. Ubuntu sees the RTX 3080 Ti Laptop GPU, driver 621.47 and 13,787 MiB free out of 16,384 MiB at entry. No compute clients or application listeners were active. Existing registered Python workers, driver and environments are reused. Initial checkout allocation 6,370,369,536 bytes, apparent 6,190,802,893 bytes. The 93 saved run directories occupy 1,094,045,696 allocated bytes.

**Experiment declared before acquisition.** Isolate the lower half-ring and then add one straight bus at the physical 100 nm edge gap. Use both established geometries: Ansys 3.1 µm centerline radius, 400 × 180 nm silicon, air above oxide; Tidy3D 5 µm radius, 430 × 220 nm silicon, oxide above and below. Run both at 20 and 24 cells/µm on explicit NVIDIA CUDA. Register the same physical port planes on each mesh; use straight-reference complex propagation to remove tangent lead phase. Record input direction, mode orientation, normalization, wavelength-dependent complex spectra, validity masks, GPU events, synchronized stepping, compilation and total time. Compare each vendor to its own geometry. The isolated Ansys coupling target and straight-pair splitting, local Tidy3D bend eigensolutions, and vendor full-device spectra are different observables.

**Predictions declared before acquisition.** For two identical coupling regions, form the single-travelling-mode round-trip multiplier by squaring the lead-deembedded circulating half-ring transfer. Locate zero wrapped-phase crossings using only contiguous qualified bins. Apply the same convention to the bare bend. No fitted phase offset, material-index tuning, loss adjustment or selected wavelength shift. Compare predicted resonant centers with existing native full-ring centers and the respective vendor centers. Use a 1 nm center tolerance and publish signed discrepancies. Check component mesh sensitivity against 0.02 absolute power and 0.10 rad phase where both powers exceed 0.01. Treat these as engineering thresholds. Inspect return leakage, passive-power balance and the validity of neglecting backscatter before interpreting the reduced model; do not infer agreement with a proprietary isolated S-matrix from a loaded spectrum.

**First acquisition.** Protocols committed at `6dff530`; the numerical worker and material implementation used by the original jobs are pinned at `d1fec83`. At 1550 nm the initial Ansys-geometry, 20 cells/µm bus launch delivered 14.594% to the other ring leg and 85.108% down the bus. The reciprocal launch gave 14.590% cross power. Bus-driven device stepping took 32.406 CUDA-event seconds and the straight bus control 29.898 s (2,975,000 cells × 5,568 steps each). The isolated bend transmitted 98.45% on the nominal window, but its reflected amplitude moved by 0.02239 between the 80% and 100% windows, above the independently registered 0.02 criterion. The ring-driven junction return also failed its nominal time-window check. Paired twofold-duration controls and device reruns were registered while preserving the original records. The quoted bend transmission is provisional under the joint gate.

**Fine-mesh intermediate check.** Both 24-cell Lumerical-geometry launches and their independent references completed. Straight-bus transit explains 0.513 rad of the 0.527 rad physical bus-through phase change between grids at 1550 nm. The initial 24-cell bend passes all 201 joint tests. The nominal two-half model places its central line at 1544.793 nm (bare semicircles 1544.315 nm), 0.207 nm below the archived native full-ring line and 5.299 nm below the filed Ansys line. The peak interpolation gives 72.46% at the predicted line, versus 71.53% at the filed line. At the same wavelength of 1550 nm the nominal prediction is only 1.782% against 67.442%. Comparison of peak heights therefore cannot establish same-wavelength agreement. The ring-driven return on this grid also warranted the registered duration extension. Per-stage timing, final masks and final values are recorded at closure below.

**Nominal campaign.** All 20 primary CUDA acquisitions completed. Nominal measurement code and full coupler spectra are committed at `38dc7c4`; this commit also pins the duration-only change used by the paired extensions. The unfitted reconstruction is in `3312423`. All Tidy3D-geometry co-directional powers meet the two-percentage-point mesh threshold at 201/201 wavelengths. The Lumerical geometry also passes except for ring self-transfer in two bins (maximum change 2.051 percentage points). Every strong through/cross channel in both geometries exceeds the physical-plane phase tolerance on all 201 bins, despite passing the within-run time-window test. On the Tidy3D geometry, the nominal 24-cell model gives 1.552% drop at 1550 nm, close to the published 2.159%, while predicting the neighboring resonance 6.496 nm too high. The independently measured 20-cell prediction is 22.851% at the same wavelength. Single-wavelength agreement does not establish calibration.

### Final measurements and remaining calibration gates

**Completed.** Four physical bend/junction cases, two independent launch directions, one hundred nanometres edge-to-edge, and 201 wavelengths from 1500 to 1600 nm. All 25 finite-height FDTDX runs executed on the same explicitly selected NVIDIA GPU. Twenty runs form the nominal campaign. Five extend the observation with the identical excitation: Ansys r20 leg reference, bend and ring-driven junction, and Ansys r24 leg reference and ring-driven junction. Every overlap in those repeats reproduced the earlier native samples byte for byte. Final bend and junction qualification was evaluated separately for each observable. No full-ring FDTD job was necessary for this checkpoint; the full-device IsoPhotonIX comparisons below use saved acquisitions.

| Geometry | Cells/µm | Bare bend transmission / return at 1550 nm | Bus → ring at 1550 nm | Predicted / vendor drop at 1550 nm | Predicted / vendor central line (nm) | Predicted minus vendor (nm) |
|---|---:|---:|---:|---:|---:|---:|
| Ansys | 20 | 98.462% / 0.12566% | 14.594% | 2.624% / 67.442% | 1545.678 / 1550.092 | −4.414 |
| Ansys | 24 | 98.763% / 0.06329% | 14.062% | 1.783% / 67.442% | 1544.793 / 1550.092 | −5.299 |
| Tidy3D | 20 | 99.606% / 0.00071% | 13.479% | 22.851% / 2.159% | 1549.247 / 1546.785 | +2.462 |
| Tidy3D | 24 | 99.667% / 0.00326% | 12.779% | 1.552% / 2.159% | 1553.281 / 1546.785 | +6.496 |

Powers in the first two measurement columns are directly projected from native electromagnetic fields. Drop and central lines in the prediction columns use the two measured halves, with common tangent lead phase explicitly removed. All four selected cases have 201/201 usable bins for that reduced prediction. The Tidy3D plot has a 0.222 nm pixel interval and lists a nominal central line at 1547.01 nm. The comparison uses the digitized maximum at 1546.785 nm. Ansys drop power is the squared magnitude of the filed complex drop-port S-parameter. Good peak heights at different wavelengths do not qualify power at a fixed wavelength. [Predictions, masks, inputs and errors](docs/verification/ring-substructure-reconstruction.json) · [Spectrum overlay](docs/verification/ring-substructure-comparison.png).

**What explains the mismatch.** In the Ansys geometry the reduced model finds the earlier native full-ring line within +0.178 and −0.207 nm on the two meshes, well inside the 1 nm criterion. Adding the bus shifts the bare phase crossing by only +0.482 and +0.478 nm. At their own predicted line centers, the model gives 70.67% and 72.41% drop versus 71.53% at the filed line. At 1550 nm the earlier native full-ring drops were 2.652% and 1.803%. These agreements localize most of the discrepancy to the round-trip phase already present in the component model. At the finer mesh, aligning the line would require +1.233 rad of round-trip phase, equivalent to a uniform guided-index increase of +0.01561 if spread around the circumference. This is a diagnostic calculation. The prediction used the original measured phases. At the exact 1548.387 nm filed Ansys port, the measured straight-bus phase index is 1.927294 / 1.912390 versus the filed modal index 1.932516; independent vertical guides corroborate both measurements. Straight-guide phase error has the right sign and scale to investigate. The source geometry and dispersive Palik materials, rotated interfaces and finite straight-to-bend transitions prevent a unique attribution. [Filed Ansys full ring](https://optics.ansys.com/hc/en-us/articles/360042800213-Ring-resonator-getting-started-Final-parameter-extraction) · [Independent raw audit](docs/verification/ring-substructure-native-audit.json).

For Tidy3D the central predicted line moves +4.034 nm under refinement, even as through and cross powers settle. The bus moves the central bare line only +0.418 / +0.374 nm. At 1550 nm, the bare-bend tangent phase moves +0.717 rad; after removing the phase of an equal length of each mesh's measured straight guide the remaining change is −0.064 rad. The measured straight-bus/straight-leg phase indices are 2.30810/2.32062 and 2.32697/2.33291; the same orientation difference appears independently in the transverse mode calculation. The two guides sit at different fractional-cell positions. In controlled straight-mode calculations, substituting the actual notebook's silicon and oxide phase indices predicts only about −0.47 / −0.54 nm of line shift under a straight-guide approximation. It does not test a dispersive full ring. The archived native Tidy3D-geometry full ring used a different wall operator at 20 cells/µm; there is no comparable reciprocal 24-cell native full-ring result. [Published Tidy3D diagram and spectra](https://www.flexcompute.com/tidy3d/examples/notebooks/RingResonator/) · [Exact material variants, local mode calculations and replay](docs/verification/isolated-ring-vendor-references.json).

**Power, phase and weak returns.** Bus-to-ring power satisfies 2 percentage points on both meshes at all 201 wavelengths for both geometries. On the final duration-selected data, Ansys ring self-transfer meets that power criterion in 195/201 bins (maximum difference 2.214 percentage points). Absolute matched-port co-directional phases failed 0.10 rad throughout the nominal sweep. On the isolated bend, transmission and return powers pass 201/201 for both stacks. Transmission phase passes 106/201 Ansys and 0/201 Tidy3D; return phase passes 32/77 and 0/14 of the bins qualified at both meshes. The settled Ansys *coupled*, ring-driven return is 0.11293% / 0.06433% at 1550 nm, with 0.05272 rad mesh-phase difference. Over the band only 18/32 jointly resolved return-phase bins pass. Tidy3D has zero jointly resolved coupled ring-return phases. Neither vendor publishes an isolated junction complex matrix for these exact fixtures. Ansys's approximately 9.61% cross power is a rounded design target. Tidy3D's separate coupler tutorial uses a 50 nm gap and different core dimensions. No direct vendor phase or weak-return pass is claimed. [Ansys design targets](https://optics.ansys.com/hc/en-us/articles/360042800293-Ring-resonator-getting-started-Design-and-initial-simulation) · [Tidy3D standalone coupler](https://www.flexcompute.com/tidy3d/examples/notebooks/WaveguideToRingCoupling/) · [Nominal complex columns](docs/verification/curved-ring-coupler-spectrum.json) · [Long-window columns](docs/verification/curved-ring-coupler-duration.json) · [Isolated bend and two independent curvature signs](docs/verification/isolated-ring-bend.json).

| Geometry and mesh | Acquisitions | Grid cells | Steps per acquisition, nominal / extended | CUDA-event seconds | Synchronized step seconds | Compile seconds | Summed worker-wall seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ansys 20 | 8 | 2,975,000 | 5,568 / 11,136 | 350.846 | 361.131 | 9.696 | 467.721 |
| Ansys 24 | 7 | 5,140,800 | 6,656 / 13,312 | 528.349 | 543.983 | 8.786 | 642.189 |
| Tidy3D 20 | 5 | 4,851,000 | 6,624 | 327.039 | 336.514 | 6.602 | 404.095 |
| Tidy3D 24 | 5 | 8,382,528 | 7,936 | 550.261 | 566.633 | 6.066 | 638.877 |
| **All physical runs** | **25** | **983,451,114,240 cell-steps** | | **1,756.494** | **1,808.261** | **31.150** | **2,152.882** |

The raw audit checks 50 native files, checksums, device identity, grid, time steps, unique acquisition IDs and 15 normalized device-launch columns. A separate sine/cosine quadrature of the 1550 nm traces reproduces the reported complex values to a worst absolute difference of 6.38 × 10⁻¹¹. CUDA-event time includes dispatch intervals; exclusive kernel-active time was not measured. Raw native data live in the protected local `datasets/ring-substructures-20261202` directory. Portable code, receipts, hashes and the chart are in Git. [Stage timings, hashes and independent field check](docs/verification/ring-substructure-native-audit.json).

**Checkpoint.** The isolated-bend qualification is in `44ed430`. The final spectra, chart, native timing manifest and independent checker are in `be52f72`. The acquisition and material stacks remain FDTDX 0.6.2, JAX/jaxlib/CUDA plugin 0.10.2, driver 621.47. Local Tidy3D 2.11.2 provided the independent CPU transverse eigensolver. No dependency, licence, runtime app or environment changes were required. Ran `.venv/bin/python -m unittest discover -s tests` (387 tests, 353 passed and 34 skipped) and the four new focused test modules in the solver environment (18 passed). Executed both coupler analysis modes, the bend analysis, reconstruction with plot and the native audit from the retained data. All five numerical reports and the PNG reproduced byte for byte. Visually inspected the final four-panel figure. The guide links, whitespace checks, verified legacy archive hashes, wheel inventory and repository size budget passed. The original failed short-window acquisitions remain available. The 1 nm commercial line-position and 0.10 rad full-band phase criteria remain open for both stacks. No UI or server was launched.

**Next discriminating experiment.** First measure nominally identical straight guides in both directions while sweeping the fractional-cell position of the core at fixed physical dimensions. Use the measured phase index at the filed Ansys port wavelength and both Tidy3D geometry material treatments (fixed approximation and exact notebook materials) as controls. Then compare matched 90° and 270° arcs with identical radius, material treatment, straight-to-curve transitions and terminal gauges. The differential phase over πR estimates bend propagation while largely cancelling common junction phase. Require stable propagation under mesh and positional refinements before repeating the full ring. A third mesh and PML-distance tests remain useful for return phase; no continuum, material-specific or commercial-return accuracy is established by the present two meshes. Circuit layout, gratings and broader engineering milestones were outside this run.

### Storage and cleanup at this checkpoint

The protected raw files total **3,285,278 payload bytes**. Fifty unique files were verified before and after relocation. Removing 26 task-owned log/cache files reclaimed 147,456 allocated bytes in the first cleanup. The later whole-campaign replay reclaimed another 1,773,568 temporary allocated bytes on exit. Final removal of the two controller logs, regenerated plotting cache and owned scratch reclaimed 53,248 allocated bytes. The released empty scheduling lock was removed. Guest free space was 784,190,832,640 bytes at session entry and 784,184,352,768 after cleanup. Physical Windows VHDX reclamation was not measured. The 93 pre-existing run directories, shared caches, solver environments, historical wheels, raw records and prior Git history are preserved.

Independent GNU du snapshots, in **allocated / apparent bytes**, from entry and after cleanup plus the scientific-evidence commit, before this status-only closure. Paths can overlap. Repeated measurements of separate paths can count shared storage again.

| Scope | Entry allocated / apparent | Final allocated / apparent |
|---|---:|---:|
| `.` | 6,370,369,536 / 6,190,802,893 | 6,377,078,784 / 6,197,133,467 |
| `.git` | 894,169,088 / 885,355,129 | 895,467,520 / 886,486,528 |
| `docs/verification` | 750,080,000 / 748,694,118 | 751,898,624 / 750,486,641 |
| `runs` | 1,094,045,696 / 1,090,511,812 | 1,094,045,696 / 1,090,511,812 |
| `.local` | 3,462,823,936 / 3,312,050,685 | 3,462,823,936 / 3,312,050,685 |
| `.venv` | 136,527,872 / 123,424,681 | 136,527,872 / 123,424,681 |
| `dist` | 6,246,400 / 6,235,213 | 6,246,400 / 6,235,213 |
| `build` | 4,747,264 / 4,162,484 | 4,747,264 / 4,162,484 |
| `frontend/dist` | 1,257,472 / 1,208,655 | 1,257,472 / 1,208,655 |
| `frontend/test-results` | 2,043,904 / 1,970,853 | 2,043,904 / 1,970,853 |
| `~/miniconda3/envs/fdtdx-gpu` | 6,528,086,016 / 6,444,401,554 | 6,528,086,016 / 6,444,401,554 |
| `~/.cache` | 6,376,849,408 / 6,360,557,294 | 6,376,849,408 / 6,360,557,294 |
| `~/miniconda3/pkgs` | 1,018,920,960 / 928,590,628 | 1,018,920,960 / 928,590,628 |
| `.local/matplotlib` | 73,728 / 68,036 | 73,728 / 68,036 |
| `datasets/ring-substructures-20261202` | 0 / 0 | 3,444,736 / 3,285,278 |

### Replaying the component experiment

From the checkout root, the FDTDX worker is `~/miniconda3/envs/fdtdx-gpu/bin/python`. Preserve the original records in `datasets/ring-substructures-20261202`; pass an empty output directory for a fresh acquisition. Each device requires its same-source, same-duration straight reference. Set `JAX_PLATFORMS=cuda` for acquisition. Use one worker at a time on this 16 GiB GPU. The two independent launches are required to measure circulating self-transfer and to test mirror reciprocity.

```bash
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
worker="$HOME/miniconda3/envs/fdtdx-gpu/bin/python"
raw=datasets/ring-substructures-20261202
fresh=$(mktemp -d)
replay=$(mktemp -d)
# Example for a fresh empty destination: straight control, then bus input into the open ring.
JAX_PLATFORMS=cuda "$worker" -m scripts.curved_ring_coupler --vendor lumerical --resolution 24 --role bus-reference --launch bus --output "$fresh"
JAX_PLATFORMS=cuda "$worker" -m scripts.curved_ring_coupler --vendor lumerical --resolution 24 --role coupler --launch bus --output "$fresh"
# Reproject existing records into new filenames. The output directory must exist.
"$worker" -m scripts.curved_ring_coupler_analysis --input "$raw" --output "$replay/curved-ring-coupler-spectrum.json"
"$worker" -m scripts.curved_ring_coupler_analysis --input "$raw" --duration-check --output "$replay/curved-ring-coupler-duration.json"
"$worker" -m scripts.isolated_ring_bend "$raw" --output "$replay/isolated-ring-bend.json"
```

After the raw analyses, the following two commands reproduce the independent field audit and the full-ring comparison using the tracked reference spectra. The verification defaults to `docs/verification`; all new outputs go into the empty replay location.

```bash
"$worker" -m scripts.check_ring_substructure_records "$raw" --output "$replay/ring-substructure-native-audit.json"
"$worker" -m scripts.reconstruct_ring_components --output "$replay/ring-substructure-reconstruction.json" --plot "$replay/ring-substructure-comparison.png"
```

Use `--vendor tidy3d` for the independent 5 µm layout and either resolution 20 or 24. For the other nominal stages run `leg-reference`, `bend` and `coupler` with `--launch leg`. The duration protocols select the reference/device pairs to rerun with `--duration-scale 2` and a separate `duration-x2` directory. Each raw receipt identifies the exact worker source, component material, native grid and device. The spectra are reduced to fundamental-mode port records; bulk field volumes were unnecessary for this measurement.

## Validated checkpoint · 2 December 2026

Baseline `8ecd616d66708f1648ddde8626545b02729bbd2e` on `feat/layout-fields-and-sketching`. The tree was clean at entry. This session delivers the first milestone A increment with a portable editable project, an engineering landing page, owned-storage controls and a real CPU/CUDA field study. Milestones B–E remain open. The previous public prerelease is v0.13.0a2. This is the sole session and milestone record.

### Entry audit

Ubuntu 24.04 under WSL2, Python 3.11.15, RTX 3080 Ti Laptop GPU, compute capability 8.6, driver 621.47, 16,384 MiB VRAM (13,870 MiB free at inspection), 30 GiB visible guest RAM. Reuse the existing Meep and FDTDX environments. Guest free space 784,115,576,832 bytes at inspection. Git contained 1,075 tracked blobs, 765,214,967 logical bytes. Historical numerical receipts are protected. No redistribution or history rewrite is authorised.

| Scope | Allocated bytes at entry | Apparent bytes at entry |
|---|---:|---:|
| Full checkout including local state | 6,444,531,712 | 6,265,858,259¹ |
| .git | 893,177,856 | 884,684,138 |
| docs/verification | 750,034,944 | 748,651,928 |
| .local (includes in-tree Meep, caches, private records) | 3,462,479,872 | 3,311,711,338 |
| .venv | 151,277,568 | 138,292,192 |
| build | 4,747,264 | 4,162,484 |
| dist | 1,581,056 | 1,570,044 |
| runs | 1,094,045,696 | 1,090,511,812 |
| frontend/dist | 67,321,856 | 67,121,659 |
| frontend/test-results | 2,043,904 | 1,970,853 |
| Shared external fdtdx-gpu environment | 6,528,086,016 | 6,444,401,554 |
| Shared user cache | 6,376,849,408 | 6,360,557,294 |
| Conda package cache | 1,018,920,960 | 928,590,628 |

¹ The first full apparent-size reading followed creation of the two small protocol files. It is a near-entry measurement.

Entry measurements used GNU du -xs -B1 and du -xs -b on each scope, plus git ls-tree -rl HEAD. Separate scope totals can overlap and count shared inodes again; guest allocation is distinct from Windows VHDX length. Installed application state directories under XDG_DATA_HOME were absent; the source service has historical in-tree state.

### Prior qualifications and open physics

The four-port coupler and three-port splitter have measured complex matrices on Meep CPU and FDTDX CPU/CUDA. The corrected Lumerical ring passed 241 numerical samples per mesh but its 24-cell central line is 1545.0 nm versus 1550.092 nm published. Drop at 1550 nm was 1.803% versus 67.442%. The Tidy3D-ring drop was 83.682% versus a digitized 2.159%. Fine Lumerical and Tidy3D grating transfers changed by 3.08 and 5.13 percentage points across grids, exceeding the two-point release criterion. Keep the rejected wall operator and all unqualified phase channels visible. Named-port layout connections and physical alignment are implemented; bend-aware routing and process-aware layout remain open. [Calibration records](docs/CALIBRATED_COMPONENTS.md) · [Circuit evidence](docs/CIRCUIT_CONNECTIONS.md).

### Gates declared at entry

- A1: create/open/save/migrate one editable finite-layout project across GUI, API, CLI and SDK. Prove execution uses the edited design. Recheck a fresh installed wheel.
- A1: audit large files, bound generated builds, expose storage inspection and implement protected cleanup. Keep historical releases and unique raw data.
- A1: predeclare an independent physical symmetry check and cross-device numerical criteria, record device, timing and uncertainty, then clean test runs.
- B: measure isolated bend and 100 nm curved coupling section phase at matched meshes before interpreting absolute ring power. Qualify generic port, material, queue and convergence features individually. C: circuit/process and inverse design. D: independent thermal/RF/semiconductor cases. E: active devices and advanced acceleration.

### Milestone evidence during implementation

Seven project tests initially passed and covered stable migrations and immutable snapshots. Four storage tests passed after correcting a test request that omitted the required solver and device. An independent clean-up test killed a worker and distinguished its disposable archive from live files, foreign files, copied marks, links and saved results. The complete pinned spatial gallery (18,336,848 bytes) was retrieved anonymously from its immutable public URL and its SHA-256 verified against the checkout. The installed compact preview takes 3,158,910 uncompressed bytes with the original spectra and selected original field samples. The complete gallery can be imported offline. No historical Git data was moved.

The first six material runs failed the predeclared 1% mirror-symmetry gate at 3.53–5.47% imbalance even though CPU/CUDA field agreement passed. Homogeneous controls passed. Explicit electric-field-grid interface averaging passed the first coarse-grid comparison. Fine meshes and standalone replays subsequently passed within the limits recorded below.

### Delivered in local 0.14.0a1

**Project and studio.** One versioned JSON document binds a shared scene, named finite-layout studies, execution settings and target. Deterministic migration covers legacy geometry and previous finite-layout configurations. GUI, FastAPI, CLI and SDK share validation. Job snapshots preserve submitted geometry, study ID, digest, arrays and the numerical implementation. The light studio includes New, Open, Recent, an admissible finite strip, explicit targets, native slice inspection, import/export, undo/redo, adjustable panes, keyboard commands and concurrent-edit detection. Specialist experiments remain accessible from the reference workspace. Documentation and release links are in the gallery. [Project architecture and public interfaces](docs/PROJECT_FILE.md) · [Studio screenshots and five browser-run receipts](frontend/evidence/studio-runs.json).

**Numerical qualification.** The experiment used an n=2 finite 3 × 0.5 × 0.5 µm strip in air, a centred Ey dipole at 1.55 µm, 0.75 µm PML and approximately 24 fs. The test integrates squared final Ey over two mirrored apertures. Acceptance was an absolute signed contrast ≤0.01 and FDTDX CPU/CUDA raw-vector relative L2 error ≤0.00005. It measures symmetry of a snapshot. No transmission coefficient follows from it. The new option averages the sampled dielectric at electric-field grid locations. Legacy configs still replay their original cell-centre scheme.

| Worker | 16 cells/µm | 24 cells/µm | Qualification |
|---|---:|---:|---|
| Meep 1.35.0 CPU | Zero observed contrast | Zero observed contrast | Both pass. A deliberate ±250 nm shift produced opposite ~1.806% contrasts. |
| FDTDX 0.6.2 CPU/CUDA | Raw-vector relative L2 0.00000251036 | 0.00000111726 | Both pass. Native inverse dielectric and axis arrays matched exactly across devices. Shifts gave +3.7732% and −3.7735% on CUDA. |
| FDTDX CUDA signed contrast | −0.00015024% | −0.00003682% | Both pass. The original six material cases remain recorded failures. |
| CUDA timing | 221,184 cells × 201 steps; 0.168573 s event, 0.172665 s synchronized, 0.689977 s compile | 746,496 × 302; 0.545099 s event, 0.557543 s synchronized, 0.68716 s compile | RTX 3080 Ti Laptop GPU, cuda:0. Events cover the stepping interval. Exclusive kernel duration was not measured. |

JAX/JAXlib and the CUDA12 plugin/PJRT were 0.10.2, CUDA runtime 12.9.79, cuDNN 9.24.0.43. The Meep worker used Python 3.11.18. Running the 18-case verifier twice reproduced every measured contrast. Standalone Python and executed Jupyter each reproduced all 10 Meep and 14 CUDA arrays byte-for-byte. The numerical receipt includes homogeneous and asymmetric controls, raw-array checksums, timing, source identity and the full run commands. An additional installed-wheel CUDA acquisition (ID 1fbd84a9bcb341d1823fda5b1f650e57) used 221,184 cells, 201 steps, 0.135358 s CUDA events, 0.138317 s synchronized, 0.700420 s compile and 9.35155 s worker total. Installed CUDA and Meep result NPZ hashes exactly matched the respective checkout 16-cell acquisitions. [Scientific receipt](docs/verification/project-field-parity.json) · [Numerical method and limits](docs/LAYOUT_FIELDS.md) · [Meep grid](https://meep.readthedocs.io/en/latest/Yee_Lattice/) · [FDTDX](https://github.com/ymahlau/fdtdx) · [JAX timing semantics](https://docs.jax.dev/en/latest/async_dispatch.html).

**Data and exports.** OS-locked, inode-marked scratch files back streamed exports. Owned leases survive active downloads, release on disconnect and can be inspected or pruned after worker termination. Archive assembly reads allowlisted regular numerical files in chunks and verifies hashes. A completed legacy Meep export preserved all 54 member digests. The core wheel offers genuine sampled gallery fields and full recorded spectra. Full reference data are optional and checked against a pinned digest. All 94 inventoried historical artifacts have distinct SHA-256 values and remain recoverable at their original tracked paths. The 25 MiB source policy explicitly accounts for the 742,204,362-byte exception set. [Dataset manifest, retrieval and size policy](docs/datasets/README.md).

**Dependencies and security.** Reused the original native environments and driver. The original pinned web dependencies returned upstream advisories for Starlette 0.49.3 and certifi 2026.6.17. The new pins are FastAPI 0.140.0, Starlette 1.10.0 and certifi 2026.11.20. Verified the three downloaded wheels against PyPI SHA-256, retained them in the existing offline wheelhouse, installed the update in the project venv and checked all 17 pinned controller packages against OSV (zero findings on 2 December). No additional numerical library or commercial licence. Hosted CI now checks this list, licence notices, Python, TypeScript, a real browser, source size, the wheel and scientific contracts. Hosted CI execution, alternate platforms, full assistive-technology review and desktop-shell qualification remain open. Starlette emits a deprecation warning for the current HTTPX test client. [Dependency notices](CREDITS.md) · [Controller checks](.github/workflows/checkpoint.yml) · [Starlette security advisories](https://github.com/encode/starlette/security/advisories) · [certifi advisory](https://github.com/advisories/GHSA-6q48-6c7w-9gw2).

### Independent review and verification

1. **Implementation review.** Verified schema migrations, duplicate IDs, bounded uploads, snapshot integrity, project-specific job history, a changed project and restore outside the checkout. Review found whole-result buffering, unexpected NPZ inclusion and symlink handling in earlier archive builders. Switched to pinned inputs and streaming hashes. Missing manifest entries now fail the size check. Bind mounts at the top of inspected state groups are skipped; active and unknown files stay protected.
2. **Physics review.** Independent neighbour enumeration, six failed legacy cases, a homogeneous control, a displaced-core reversal, both meshes and synchronized CPU/CUDA checks support the stated qualification. Corrected a float32 reciprocal reconstruction test that initially demanded exact equality against an ideal value. Native coefficients remain exactly checked. A corrected test located notebook output in its per-run directory. No ring or grating agreement gate was relaxed.
3. **Product and installation review.** Tested widths of 390, 1280, 1440 and 3840 pixels and inspected before/after screenshots. A new strip initially exceeded the mesh budget and was replaced by an admitted 3 × 0.5 × 0.35 µm model. The new GUI run measured 164,475 cells, 336 steps, 35.024 fs, peak |E| 8.332 arbitrary source units and 3.829 s solver wall time. Four migrated coupler runs produced identical arrays. The previous packager missed lazy JS/CSS. The new packager verifies the Vite manifest and includes all 12 current assets. A dependency update revealed a disconnect test with an incomplete ASGI scope. The fixed check verifies lease release on the supported protocol; the response sends bytes before releasing its descriptor.

The controller command was `.venv/bin/python -m unittest discover -s tests -v`. Final suite ran 372 tests, 340 passed and 32 requested separate native dependencies. Native follow-up is recorded in the closing accounting. The 34 focused science/project compatibility tests and 32 frontend geometry/sketch tests passed. The full project browser flow, legacy geometry with WebGL loss/recovery and legacy edit history passed. The installed browser exercised create, lazy views, persist and reopen. Preserved original [before](frontend/evidence/studio-before.png), [home](frontend/evidence/studio-projects.png), [editor](frontend/evidence/studio-design.png) and [measured field](frontend/evidence/studio-fields.png) images.

Clean offline installation and upgrade from 0.13.0a2 both passed in a disposable Python environment. The registration file was byte-identical after upgrade. Rebuilt the wheel from the sdist and compared all 163 selected runtime files and public Python modules with the checkout. Local wheel SHA-256 is `be1bd05438ea2ae29afa8d6466b1d88338a7df40cfc8b8374933fe908d113a1b`; sdist SHA-256 is `5533c8ba6edaac2d9f1266d3c3516e181838122b1081c19c1f00d56b366161d0`. Run `isophotonix web` in the project venv or install the wheel from `dist`. Additional checks included `python scripts/check_size_budget.py --verify-archives --wheel dist/isophotonix-0.14.0a1-py3-none-any.whl`, `python scripts/check_guide_links.py`, `python scripts/check_dependency_advisories.py`, `python -m compileall -q backend scripts src`, `python -m tabnanny backend src`, `pnpm run build` and `node --test geometry-model.test.mjs sketch-geometry.test.mjs`. Use the project-field receipt's reproduce command for real CPU and CUDA measurements.

### Open gates and next implementation order

| Area | Current limit | Next independently checkable step |
|---|---|---|
| A · project coverage | The unified project currently runs finite-layout field studies. Specialized modal, calibration, MPB and BeamZ studies retain their existing entry points. | Add a versioned project study for existing finite-height two-port scattering. Share one scene and two port reference planes. Test migration, malformed ports, Meep CPU and FDTDX CUDA, undo/reopen and Python/Jupyter replay of complex coefficients. |
| A · packaging and accessibility | Local browser/WSL2 wheel verified. Hosted CI, formal accessibility, native-shell/platform installers and removal of the historical Git burden remain open. | Run CI when publication is authorized. Test keyboard focus and a screen reader across the project and slice views. Move one optional historic dataset only after a second retrieval location, round-trip checksums and licence review. |
| B · calibrated components | Historical ring through/drop phase RMS errors remain 0.5745/0.6519 rad. Lumerical drop at 1550 nm was 2.652% and 1.803% at 20/24 cells/µm versus 67.442% published. Tidy3D ring and grating power/phase gates also remain open. The finite-strip symmetry result qualifies only its stated test. | Measure isolated bend propagation phase and the 100 nm curved bus–ring coupler on the same physical reference planes at two meshes. Reconstruct the ring pole and compare detuning before another expensive full ring. For each grating, hold source, etch, receiver and aperture fixed and test mesh sensitivity against the two-percentage-point bound. |
| C · layout/process/circuits | Named-port connections exist. Physical bend-aware routing, process layers, hierarchy, GDS round trips, DRC and compact-model circuit assembly require qualification. | Route one two-port connection with a declared bend radius, check path continuity and clearance, export and reimport a test cell and compare physical geometry. |
| D · multiphysics and materials | General 3D causal dispersion, loss, anisotropy and thermal/RF/carrier coupling lack independent qualification here. | First validate a passive dispersive film against a transfer-matrix or measured reference over a fixed band. Treat temperature/heating and RF as separate conservation checks. |
| E · on-chip lasers/acceleration | Passive cavity benchmarks exist. Active gain, threshold, carriers, thermal light–current curves, quantum, distributed/multi-GPU and other GPU vendors remain unqualified. | Demonstrate loaded/unloaded cavity Q and distinguish bus coupling from internal loss before fitting an active model. Benchmark any new GPU method against a trusted CPU reference. |

After correcting the optional strip starter, the final packaged Meep CPU and FDTDX NVIDIA workers again returned the exact reference arrays. Post-starter wheel CUDA acquisition eb4b0fbe4ede41fe9f1f1e6a3fe12c4f measured 0.174329 s CUDA events, 0.177855 s synchronized stepping, 0.784387 s compilation and 10.63428 s worker total at 221,184 cells × 201 steps. It ran on cuda:0. The browser check also passed against this exact build.

A separate OSV lookup of the original frontend lock found ten advisory IDs for the Vite 7.2.2 build server across 80 pinned package versions. The shipped UI is static and runs through the loopback Python service. The engineering checkpoint includes the build tool in its dependency audit.


The build now pins Vite 7.3.8 and esbuild 0.28.2. The frozen frontend install, typecheck, production build, 32 model tests and a 24.453 s real GUI acceptance run passed. The new strip and coupler again produced identical arrays. Upstream OSV returned zero advisories for all 80 final locked npm versions and 17 controller pins. The Vite MIT notice is included in the wheel. The last packaging-only change affected that notice and the wheel RECORD; all computational and GUI files were identical to the tested artifact. The finished wheel is 2,641,852 bytes (prior public 0.13.0a2 wheel 9,189,312 bytes), the sdist is 2,604,228 bytes. [Build tool releases](https://github.com/vitejs/vite/releases) · [Dependency audit](scripts/check_dependency_advisories.py).

The installed post-Vite build repeated the 16-cell strip on Meep CPU and NVIDIA, with exact saved NPZ comparisons. CUDA acquisition 0b7e1b2524f24f48a539c066b21d2fd0 measured 0.164105 s CUDA events, 0.168995 s synchronized stepping, 0.737595 s compilation and 10.11333 s worker total (221,184 cells, 201 steps, cuda:0). All three installed-build timings in this record are separate from the 25 CUDA acquisitions in the numerical receipt.

**Native test closure.** All 32 skipped controller checks passed in the existing worker environments: nine on the Meep interpreter (718.988 s, including real volumetric ports and tapers) and 23 on the FDTDX/scientific interpreter (11.498 s, repeated in 12.440 s). Together the application and workers passed all 372 distinct tests. To reproduce, capture the complete verbose unittest log and use the registered worker Python with the selector below. The FDTDX worker here supplies scientific CPU dependencies. The separate field receipt exercises actual NVIDIA hardware.

```bash
.venv/bin/python -m unittest discover -s tests -v > /tmp/isophotonix-unittests.log 2>&1
.local/meep-conda/bin/python scripts/check_native_tests.py /tmp/isophotonix-unittests.log --worker meep --controller-site "$PWD/.venv/lib/python3.11/site-packages"
~/miniconda3/envs/fdtdx-gpu/bin/python scripts/check_native_tests.py /tmp/isophotonix-unittests.log --worker fdtdx --controller-site "$PWD/.venv/lib/python3.11/site-packages"
```

### Checkpoint close and measured disk use

Baseline `8ecd616d66708f1648ddde8626545b02729bbd2e`. Commit `e5c892c` established the permanent root instructions and sole development record. Commit `a9a707249271c99d5b2b02923ca7ac2c5cf9669c` implements the tested checkpoint on `feat/layout-fields-and-sketching`. The status-only closing commit is identifiable with `git log -1 -- DEVELOPMENT_STATUS.md`. All commits are local. The public release remains v0.13.0a2.

| Scope | Allocated at entry → after cleanup (bytes) | Apparent after cleanup (bytes) |
|---|---:|---:|
| Checkout including Git and local state | 6,444,531,712 → 6,370,344,960 | 6,190,785,432 |
| Git directory | 893,177,856 → 894,148,608 | 885,342,142 |
| Historical and new scientific receipts in docs/verification | 750,034,944 → 750,080,000 | 748,694,118 |
| In-tree .local | 3,462,479,872 → 3,462,823,936 | 3,312,050,685 |
| Project .venv | 151,277,568 → 136,527,872 | 123,424,681 |
| Earlier build staging | 4,747,264 → 4,747,264 | 4,162,484 |
| Distribution artifacts | 1,581,056 → 6,246,400 | 6,235,213 |
| All 93 pre-existing saved run directories | 1,094,045,696 → 1,094,045,696 | 1,090,511,812 |
| Frontend compiled output | 67,321,856 → 1,257,472 | 1,208,655 |
| Existing frontend test-results | 2,043,904 → 2,043,904 | 1,970,853 |
| New retained screenshots and compact browser receipt | 0 → 348,160 | 335,212 |
| External FDTDX environment | 6,528,086,016 → 6,528,086,016 | 6,444,401,554 |
| Shared user cache | 6,376,849,408 → 6,376,849,408 | 6,360,557,294 |
| Conda package cache | 1,018,920,960 → 1,018,920,960 | 928,590,628 |
| Top-level legacy .local logs | 3,022,848 → 3,022,848 | 2,958,578 |

These scope measurements were taken just after the implementation commit and before saving this closing section. The checkout occupied **74,186,752 fewer allocated bytes** at that point. Three verified web-dependency wheels account for the small .local increase. Measured temporary and retired allocations include the following:

- Removed 114 superseded Vite fingerprints (71,733,248 allocated bytes, including intermediate builds), verified against the complete 12-asset Vite graph. A further patch replaced that output with another 12-asset production build.
- Removed one 581,632-byte allocated historical wheel after confirming an independent byte-identical copy and published digest. Retained the previous 0.8 and 0.9 wheels because exact alternative copies were not established. The current configuration has one verified wheel/sdist pair. Earlier ignored build staging includes 22 files without an exact matching retained wheel member; the 4,747,264-byte staging area was preserved as a unit. No historic checkout or user environment was destroyed.
- Removed 324,714,496 allocated bytes of owned scientific scratch, 16,154,624 and 6,070,272 bytes of two WSL browser QA runs, and 5,066,752 bytes of regenerated Python bytecode. The private packaging and upgrade test directory went from 184,881,152 allocated bytes (173,890,089 apparent) to zero. The released files retained 5,246,976 shared allocated bytes, leaving 179,634,176 uniquely allocated bytes removed there. Removed a 4,096-byte temporary wiring script and an empty 4,096-byte scratch directory. The enumerated WSL cleanup events total 603,963,392 bytes across the session and include newly generated temporary data.
- Windows browser QA removed 1,425,408 allocated bytes of temporary output. The isolated patched frontend staging tree was removed (98,156,544 visible allocated bytes including hard links; physical savings cannot be inferred). The existing shared pnpm cache stayed at 20,799,488 allocated bytes. Restored the reused build mirror. DrvFS reported 775,225,344 allocated and 767,252,521 apparent bytes for that shared mirror. The historical Windows 0.13.0a2 release folder remained intact.
- Guest free space measured 784,191,074,304 bytes at closing inspection. The Windows volume had 722,850,152,448 bytes free. Whole-volume free space can change independently of this checkout. No VHDX compaction, history rewrite, remote push, release or public upload occurred.

Source-size exceptions and working-copy SHA-256s passed. The principal local guide links, wheel inventory, final package notices and screenshot checksums passed. The ordinary app and temporary services were closed, the GPU had no active compute process in WSL and the owned temporary work directories were removed.
