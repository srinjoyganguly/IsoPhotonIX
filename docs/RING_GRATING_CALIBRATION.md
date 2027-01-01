# Ring spectra and grating radiation

The ring studies launch a guided mode and measure transmission, reflection and the two upper-bus outputs. The grating studies measure radiation from a guided input and, in a separate experiment, coupling from an incident Gaussian beam. The tables identify the physical dimension, mesh, solver and execution target for each measurement.

## The curved-wall change failed its independent finer-mesh test

The revised dielectric interface applies four reciprocal edge couplings derived from the local Maxwell jump conditions. The 20-cell/µm test used identical materials, layout, source and power-normalized port modes before and after the change. At each device's own central drop maximum, reflected power decreased from 0.04524 to 0.01640 and add-port power from 0.04521 to 0.01659. These are relative reductions of 63.74% and 63.30%. The central wavelength moved from 1548.000 to 1549.200 nm against Ansys's sampled 1550.092 nm. Drop power increased from 0.67130 to 0.74653 against 0.71532. The revised spectral linewidth was 1.4850 nm and its linewidth-derived Q was 1043.25. The reduction resolved no unique temporal pole. [Preregistered optical gates](verification/ring-matched-wall-device-protocol.json) · [Measured four-port comparison](verification/ring-matched-wall-device.json) · [Power spectra](verification/ring-matched-wall-device.webp)

All four native powers and phases passed their measurement masks at the revised central peak. Across the full spectrum, 0/105 common eligible reflected-phase samples and 0/103 add-phase samples agreed between the wall treatments within 0.10 rad. The distinct published Tidy3D ring retains its separately measured +2.99 nm central-resonance difference. The r20 wall test met the thresholds for an independent r24 confirmation. The revised device required 1065.647 CUDA-event seconds for 111,966 steps across 3,601,360 cells. The matched straight launches required 45.243 and 46.280 seconds. [GPU acquisition ledger](verification/ring-gpu-acquisitions.csv) · [Registered finer-mesh confirmation](verification/ring-matched-wall-r24-confirmation-protocol.json) · [Verified Python and notebook replay](verification/ring-portable-replay.json)

The independent 24-cell/µm simulation ran 134,360 steps on 6,250,272 cells in 1,913.267 CUDA-event seconds. The new native straight references took 78.441 and 81.072 seconds. At each wall's own validated central peak, the revised model **increased** reflection by 23.52% and add-port power by 23.68%. Its central wavelength moved from 1550.400 to 1551.700 nm and drop power fell from 0.67483 to 0.65372. The corresponding linewidth was 1.61546 nm and linewidth-derived Q was 960.55. Increasing the mesh from 20 to 24 cells/µm therefore changed the revised central wavelength by 2.500 nm and the peak drop power by 0.09282. Both exceed the registered 0.30 nm and 0.02 tolerances. [Four-port fine-mesh measurement](verification/ring-matched-wall-r24-device.json) · [Measured spectra](verification/ring-matched-wall-r24-device.webp) · [All common-plane frequency comparisons](verification/ring-matched-wall-meshes.json.gz)

At the identical filed wavelength of 1550.092077 nm, the revised drop powers are 0.30839 and 0.11414 on the two meshes, against Ansys's 0.71532. Across jointly eligible frequencies, through phase agrees between the revised meshes within 0.10 rad at 714/966 samples and drop phase at 613/883. Reflection and add have zero common eligible phase samples. The curved-wall change itself moved the central line red by 1.2 and 1.3 nm on the two meshes, while the reverse-power changes had opposite signs. The separate Tidy3D benchmark retains its +2.99 nm discrepancy. The revised model remains experimental.

The 24-cell blue line stayed at 1525.400 nm while its power rose from 0.76286 to 0.80110 across the three acquisition windows. Its 0.03824 drift exceeds 0.02. The red and central peaks passed the same tests. In the [longer run](verification/ring-r24-duration.json) the first 16,795 samples of both the port and magnetic probe traces match exactly. After 268,728 steps, the blue peak power spans 0.83116–0.83334. All three lines pass the time-window checks. The central wavelength remains 1551.7 nm. The [independent 28-cell run](verification/ring-r28-device.json) completed 156,753 steps on 9,752,832 cells. At matched physical duration, going from 24 to 28 cells/µm moves the peak from 1551.7 to 1546.4 nm and raises the peak drop fraction from 0.65372 to 0.76994. The measured −5.30 nm and +11.62 percentage points exceed the 0.30 nm and 2 percentage point limits. The longer 24-cell centre height was 0.65030. [Duration-only protocol](verification/ring-r24-duration-protocol.json) · [Independent finer-grid protocol](verification/ring-r28-independent-protocol.json) · [Source-certified material](verification/ring-r28-material.json)


## Paired vertical registration at 24 and 28 cells per micrometre

The [four-port experiment](verification/ring-grid-z-result.json.gz) moved the vertical lattice from half a cell to zero offset without changing the physical device. We used the same three time windows (80%, 90%, 100%), launch reference convention and 1,003 wavelengths. Both central peaks passed the temporal tests on both placements.

| Cells/µm | Half-cell centre (nm) | Zero-offset centre (nm) | Zero-offset drop power | Measured shift (nm) | Predicted with local bend (nm) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 1551.7 | 1546.1 | 0.738456 | −5.6 | −6.340 to −6.277 |
| 28 | 1546.4 | 1555.0 | 0.752446 | +8.6 | +9.254 to +9.396 |

Refinement changes the centre by −5.30 nm on the half-cell lattice and +8.90 nm at zero offset. Their difference is +14.20 nm. The registration strongly affects the result, yet neither placement meets 0.30 nm. The zero-offset height change of +1.399 percentage points meets the two-point limit only at the central peaks. The 1519.6 nm line at 24 cells/µm is unqualified because the drop fraction spans 0.03336 across the windows. Relative to the Ansys central wavelength the zero-offset errors are −3.992 and +4.908 nm.

At matched wavelengths, power passes within two percentage points for 951/1003 reflection, 424/942 through, 485/987 drop and 952/1003 add-side comparisons. Through and drop phase pass within 0.10 rad for 44/933 and 0/891. Neither reverse channel has a common eligible phase. Replaying the signed integrals directly reproduced all 48,144 entries to within 4.51 × 10⁻¹³.

The [original forecasts](verification/ring-grid-z-forecast.json) predicted both signs and overestimated both magnitudes. [Finite phase transport](verification/ring-transport30-score.json.gz) gave 108 roots on each mesh. Even the closest miss exceeds 0.55 nm. Only the 24-cell test of that additional model was prospective. No wavelength correction or averaging of the two lattices is justified by these data.

## Loaded ring with the filed vertical mesh registration

The independently acquired 20 and 24 cells/µm devices used the filed vertical placement, the same physical 400 × 180 nm strip, 100 nm gaps and 3.1 µm radius, and independently acquired straight references. Peak drop power agrees within **0.00353**, but the central wavelengths differ by **2.400 nm**, exceeding the registered 0.30 nm mesh limit. The 24-cell peak lies 0.308 nm above the Ansys value, while the 20-cell peak lies 2.092 nm below. The closer commercial wavelength at 24 cells/µm cannot qualify a mesh-independent device.

| Observable | 20 cells/µm | 24 cells/µm | Ansys reference |
| --- | ---: | ---: | ---: |
| Short-wavelength peak and drop power | 1522.300 nm / 0.34884 | 1524.100 nm / 0.78663, window failed | 1524.637 nm / 0.31634 |
| Central peak and drop power | 1548.000 nm / 0.67130 | 1550.400 nm / 0.67483 | 1550.092 nm / 0.71532 |
| Long-wavelength peak and drop power | 1575.200 nm / 0.58608 | 1577.600 nm / 0.74988 | 1577.241 nm / 0.66292 |
| Fine central drop linewidth / spectral Q | 1.62440 nm / 953.02 | 1.56160 nm / 992.82 | Q 1091.09 |
| Loaded peak motion from its original registration | +2.900 nm | +5.200 nm | — |
| Predicted motion from the local bent guide | +1.017 to +1.073 nm | +6.005 to +6.341 nm | — |

All three 20-cell peaks pass the original time-window test. Neither full device produced a unique qualifying central time-domain pole. The matched 20-cell straight references gained 0.103436 rad over 7.7 µm, consistent with the independently predicted index change within 5.1 × 10⁻⁸. The isolated bend prediction missed the full-device displacement in opposite directions on the two meshes. [20-cell GPU measurements](verification/ring-vertical-r20-device.json) · [Matched straight transfers](verification/ring-vertical-straight-r20.json) · [Cross-mesh comparison](verification/ring-vertical-two-mesh.json)

![Native central drop and reflected power, with through and drop differences measured at identical wavelengths on the two meshes](verification/ring-vertical-two-mesh.webp)

At the **same Ansys resonance wavelength**, the 20-cell reflection/through/drop/add-side powers are **0.00105 / 0.88546 / 0.09038 / 0.00106**. The small reflected power there reflects the detuning. At the **native 20-cell peak**, the four powers are **0.04524 / 0.03535 / 0.67130 / 0.04521**. The two reverse waves are nearly equal and opposite over 17 jointly eligible central bins. Their amplitude ratio spans 0.99932–1.00192, with a maximum 0.00149 rad deviation from their mean relative phase. The two-anchor model meets the joint power/phase bound in 19/21 final-window points on each reverse channel, and 15/21 in the earliest window. [Counter-propagating fields](https://github.com/srinjoyganguly/IsoPhotonIX/blob/baffd4cd5c2736ecd732225358d3d4c6f55fbca9/docs/verification/ring-counterchannels-r20.json) · [Held-out complex fields](verification/ring-backscatter-ratio-r20.json.gz)

At common ±3.85 µm planes, phase agrees between meshes within 0.10 rad at **734/972 through**, **678/964 drop**, **0/33 reflection**, and **0/35 add-side** eligible bins. At the separate Ansys planes, 104/992 eligible 20-cell through/drop relative phases exceed 0.20 rad. At the filed port-mode wavelength (1548.387 nm), the 20-cell device operates close to its own resonance. Its through and drop phase residuals are +0.781 and −1.906 rad. The conditional bare-lead estimate is −0.379 to −0.313 rad. A common bare-lead phase cannot explain that near-resonant pair. [Commercial phase tests](verification/ring-phase-invariants-r20.json) · [Filed axial-grid budget](verification/ring-axial-lead-phase-r20.json)

The 20-cell GPU device took **958.267 CUDA-event seconds** for 111,966 time steps on 3,601,360 cells. The two 5,244-step straight references took **42.034 and 41.917 CUDA-event seconds**. The two smaller capacity probes added 4.947 seconds. These durations are recorded separately from compilation, host setup and board observations. [40 distinct measured ring GPU acquisitions](verification/ring-gpu-acquisitions.csv)
The Ansys project places the silicon mid-height halfway between neighboring longitudinal-electric samples. On the native **24 cells/µm** mesh, translating the entire silicon/oxide stack by 20.833 nm while preserving its physical dimensions moved the central peak **from 1545.200 to 1550.400 nm**. The published central peak is **1550.092077 nm**. The measured error fell from 4.892077 to **0.307923 nm**. Each simulation used two newly matched straight-guide references and a source frozen from the lower one for its device. In the new three acquisitions the ring and buses retained their 400 × 180 nm cross-section, 100 nm gaps and 3.1 µm radius. [Protocol](verification/ring-vertical-device-protocol.json) · [Native comparison](verification/ring-vertical-device.json) · [Published Ansys example](https://optics.ansys.com/hc/en-us/articles/360042800213-Ring-resonator-getting-started-Final-parameter-extraction)

![Actual original and half-cell FDTDX drop spectra and four-channel commercial power errors](verification/ring-vertical-device.webp)

| Resonance | New native wavelength and drop power | Ansys wavelength and drop power | Native window check |
| --- | --- | --- | --- |
| Short wavelength | 1524.100 nm, 0.78663 | 1524.637 nm, 0.31634 | Failed. Peak power changed 0.03571 between windows, over the 0.02 limit. |
| Central | 1550.400 nm, 0.67483 | 1550.092 nm, 0.71532 | Passed. All three windows located the same peak. Power span was 0.00196. |
| Long wavelength | 1577.600 nm, 0.74988 | 1577.241 nm, 0.66292 | Passed. Peak power span was 0.00215. |

The two straight references independently gained **0.595642 rad** across their unchanged 7.75 µm propagation length at 1548.387 nm, equivalent to Δn_eff = **0.01894014**. The independent Yee calculation predicted the straight change within 2.85 × 10⁻⁷ in index in all three windows. Both signed local bent-guide operators predicted a 6.005–6.341 nm redshift. The actual full-device displacement was **5.200 nm**, 0.805–1.141 nm below that interval. The finer 0.025 nm drop-power analysis measured a native peak at 1550.375 nm, linewidth **1.56160 nm**, and loaded half-power **Q = 992.82**, versus published **Q = 1091.09**. Independent time-domain harmonic inversion found no unique qualifying central pole. The frequency-domain linewidth passed its standalone checks. [Measured lead transfers](verification/ring-vertical-straight-transfers.json) · [Time and spectrum checks](verification/ring-vertical-device.json)

At the **same 1550.092077 nm** commercial wavelength, native reflection/through/drop/add-side powers were **0.04893 / 0.14102 / 0.60106 / 0.04853**. Ansys gives **0.00101 / 0.03619 / 0.71532 / 0.00110**. At the **native** central peak those powers were **0.05720 / 0.03297 / 0.67483 / 0.05651**. Both excess counterpropagating channels are measurable in this loaded device. Their near-equal power is consistent with backscattered light reaching both buses. It does not locate a scatterer or identify the much smaller effect of adding the upper bus in the earlier phase-section experiment.

A subsequent test checked whether these two outputs could be explained by a nearly flat source return. At the central resonance, matching both port-phase floors leaves 17 bins. The add-side/reflection amplitude ratio ranges from 0.99398 to 1.00212, with phase within 0.0133 rad of opposite signs. Across three to five linewidths on both sides, the **maximum** measured background plus its floor remains below the **median** in-band amplitude minus its floor by 0.14797 in reflection and 0.14575 on the add side. The two straight references have reflection amplitudes of only about 5.93 × 10⁻⁵ at the published peak. These observations distinguish resonantly enhanced counterpropagating scattering from a wavelength-independent direct background in this measurement. The coherent pair still permits several local or distributed scattering mechanisms. [Declared shoulder test](verification/ring-counterchannel-spectrum-protocol.json) · [Measured paired responses](https://github.com/srinjoyganguly/IsoPhotonIX/blob/baffd4cd5c2736ecd732225358d3d4c6f55fbca9/docs/verification/ring-counterchannels-r24.json)

Across eligible bins the mean absolute through/drop power errors fell from **11.97 / 8.32** to **1.54 / 0.98 percentage points**, respectively. Mean reflection and add-side errors stayed near **0.35 percentage points**. At the common filed reference planes and fixed central mode profile, absolute phase was within 0.10 rad at **8/46** eligible reflection, **1/979** through, **27/967** drop, and **11/47** add-side bins. Phases below the measured floor remain ungraded. The public Tidy3D example uses a separate 5 µm radius, oxide-clad ring. Its earlier native result supplied 240/241 eligible bins and a 1550.0 nm peak versus the digitized 1547.01 nm peak. That geometry supplies a separate commercial comparison. [Channel masks and complex values](verification/ring-vertical-device.json) · [Tidy3D ring](https://www.flexcompute.com/tidy3d/examples/notebooks/RingResonator/)

The 284 × 262 × 84 cell device ran 134,360 steps in **1880.834 CUDA-event seconds**. References took **67.763 and 74.463 seconds**, and separate memory probes consumed **10.992 seconds**. The unchanged measured-bulk sensitivity at the half-cell registration predicts a further **−0.964 to −1.020 nm** shift using the actual filed indices at 1548.387 nm. This would worsen the remaining absolute discrepancy by up to **0.404 nm**. The preregistered remedy test therefore withheld that full GPU run. Full-ring mesh convergence, sideband amplitude, absolute phase and weak-channel attribution remain open. [GPU ledger](verification/ring-gpu-acquisitions.csv) · [Measured-material control](verification/ring-filed-bulk-registration.json) · [Independent second-mesh protocol](verification/ring-vertical-r20-device-protocol.json)

A two-mode check tested whether a frequency-independent coupling between counter-propagating resonances could predict the recorded return. Such a model requires the inverse ratio of the reverse wave to the drop wave to be affine in angular frequency. Two qualified shoulder bins at 1549.7 and 1551.1 nm fixed that relation. For the 24-cell mesh, all held-out reverse powers were within 0.02 on all three observation windows. Final-window phase lowered the joint power/phase counts to 14/17 for reflection and 15/19 for the add-side, below the registered 90% requirement. The add-side covered both outer and central holdouts. The reflection had only two eligible outer bins. These measurements constrain a simple doublet explanation without establishing the location of the scatterer. [Registration](verification/ring-backscatter-ratio-protocol.json) · [Independent-bin predictions](verification/ring-backscatter-ratio-r24.json.gz)

### Independent tests of the guide and curved-wall material

The physical strip has a 400 × 180 nm silicon rectangle, oxide below and air above. On an independent conforming triangular mesh the high-order straight quasi-TE index spans **1.914524–1.914630** at 1548.387 nm. Expanding the box to 4 µm while reversing the element diagonal changed the high-order result by 6.2 × 10⁻⁸. The original first-order check failed at 14 elements over the height. The 24/32 pair also failed because the 24-element error was 0.002188. The 32/40/48 errors fell to 0.001782, 0.001588 and 0.001479, all inside the original 0.002 limit. Both element orders separately reproduced the homogeneous rectangular-guide analytic control. [First FEM measurement](verification/ring-conforming-fem.json) · [24/32 check](verification/ring-fem-order-crosscheck.json) · [32/40/48 check](verification/ring-fem-final-pair.json) · [FEMwell vector solver](https://github.com/HelgeGehring/femwell/blob/main/femwell/maxwell/waveguide.py)

Against that straight-guide interval, moving to the half-cell vertical placement **worsens** absolute native propagation-index error by 0.00331 at 20 and 0.01446–0.01467 at 24 cells/µm. The 24-cell loaded commercial peak nevertheless moved closer by 4.584 nm. A separate 112/128-cell local Maxwell refinement passes the prespecified index span on the straight mode and both signed curvatures. It favors the unshifted 24-cell native straight index and one signed curvature, and the translated mesh for the opposite curvature. These independently computed controls show why choosing the mesh placement that gives the closest commercial resonance can conceal discretization error. [Refined local-mode bracket](verification/ring-local-refinement-extension.json)

A first attempt to change the four shared oblique-wall coefficients sampled the exact material quadrant between adjacent electric-field edges. It preserved passivity and reciprocity, but increased manufactured interface RMS error by 7.99% for normal displacement and 6.56% for tangential electric field. It did not qualify for a GPU run. [Rejected quadrant test](https://github.com/srinjoyganguly/IsoPhotonIX/blob/baffd4cd5c2736ecd732225358d3d4c6f55fbca9/docs/verification/ring-shared-quadrant.json)

A second construction keeps the existing dielectric diagonals and solves for bounded reciprocal links that satisfy the local Maxwell interface conditions. The independent test used exact fields of a dielectric disk and annulus in a uniform static field. Continuity of potential and normal displacement fixes the analytic field in each polar region. The annulus check covered both native meshes of the same physical curvature and two lattice origins. The new links reduced annular field RMS error by **36.58% and 36.69%** for the two incident polarizations. Independent disks improved by **16.37% and 18.59%**. A static check qualifies the constitutive construction for a native optical trial. The actual time-domain reverse powers determine whether it improves the loaded ring. [Registered physical test](verification/ring-matched-wall-protocol.json) · [Analytic field comparisons](verification/ring-matched-wall.json) · [Dielectric cylinder derivation, section 4.5](https://ocw.mit.edu/courses/6-013-electromagnetics-and-applications-spring-2009/6161c652ae2051e05a001cfe8350457c_MIT6_013S09_chap04.pdf#page=21)
### Absolute phase and relative phase on the two strong ports

At the four physical Ansys port planes, 951 wavelengths have jointly eligible through and drop phase at 24 cells/µm. The relative through-to-drop phase error is 0.00589 rad at the median and 0.04250 rad at the 95th percentile. **Nineteen bins exceed 0.20 rad**, including a −0.41873 rad error at the published central resonance. No shared input rephasing can bring both ports inside their ±0.10 rad criteria at those bins. The accumulated phase over continuous eligible 2 nm intervals agrees within 0.10 rad for 883/918 through intervals and 732/795 drop intervals. Reflection and add-side agree in 0/9 and 2/10 eligible intervals, respectively. The original absolute-phase errors and thresholds still apply. [Phase tests and exclusions](verification/ring-phase-invariants-r24.json)

The commercial project stores one straight-port eigenmode at 1548.387097 nm. Its 8.4 µm lead spans 196 filed axial grid cells of 42.8571 nm. Integration of the fixed-material Yee propagation relation across those cells predicts a native-minus-filed lead phase of −0.35448 to −0.28791 rad across the two Courant endpoints. The axially continuous filed eigenmode alone gives −0.04046 rad. Measured full-device through and drop residuals are −0.26719 and −0.24745 rad, outside the discrete interval by 0.02072 and 0.04046 rad. This bounds one physical contributor at one wavelength. The separate published S file does not identify its originating solver timestep or material update. Internal coupler and cavity phase remains in the optical measurement. [Filed-grid integration and native fields](verification/ring-axial-lead-phase-r24.json) · [Independent Yee operator check](verification/ring-yee-phase.json)


## Reproducing the eight-period grating comparison

The local silicon grating extends uniformly in its transverse direction. It has eight 620 nm periods, a 260 nm ridge, a 160 nm etch and a 100 nm residual film. A guided input illuminates the eight teeth. Upward radiation, downward radiation and the two guided outputs are separate measured fractions of injected power. Fiber coupling for the finite-width device requires its fiber field and physical aperture. [Source design](https://www.flexcompute.com/tidy3d/examples/notebooks/GratingCoupler/) · [Geometry and acceptance criteria](verification/grating-xz-sampling-protocol.json)

| Measurement at 1550 nm | Guided through | Guided return | Upward | Downward |
| --- | ---: | ---: | ---: | ---: |
| FDTDX, 40 cells/µm, NVIDIA | 0.15824 | 0.08629 | 0.53932 | 0.17459 |
| Meep, 40 cells/µm, CPU | 0.15705 | 0.08725 | 0.54240 | 0.17332 |
| Meep, 60 cells/µm, CPU | 0.15858 | 0.08581 | 0.53843 | 0.17548 |

FDTDX used 354.35 seconds of elapsed CUDA events across 14 native field integrations. Six independent Meep calculations used 267.78 seconds of worker wall time on one CPU thread. For the full five-wavelength comparison with Meep at 60 cells/µm, the largest difference in any of the four directional powers was 0.00308. The largest through and return phase differences at the physical ports were 0.0684 and 0.0912 rad. At equal 25 nm spacing, the 1550 nm return phase differed by 0.1082 rad and exceeded the 0.10 rad acceptance limit. [GPU spectra, timing and masks](verification/grating-xz-sampling.json.gz) · [Independent Meep measurements](verification/grating-xz-meep.json)

Holding Maxwell spacing at 25 nm while averaging the material over 50 nm in the etch direction changed the 1550 nm through phase by −0.4411 rad at the tooth boundaries. Averaging across the groove edges along the propagation direction changed the phase by +0.0062 rad. The return phase remained sensitive to the averaging origin. This comparison resolves a local source of phase error in the invariant slab. Mapping the radiated field into the commercial design's fiber mode remains a separate finite-width benchmark. [Phase-plane definition](verification/grating-xz-reference-planes-protocol.json)

The checkout contains every plotted measurement in the two small committed JSON receipts. Run the following command from the repository root to regenerate the reviewed 2065 × 1347 figure directly at its offline path. The Meep environment supplies Matplotlib 3.10.9. [Figure provenance](verification/grating-xz-figure.json)

```bash
PYTHONPATH=. .local/meep-conda/bin/python scripts/plot_registered_calibration.py grating \
  --output datasets/calibration-figures/grating-coupon.png
```

## What accounts for the 4.892 nm Ansys ring offset?

The workbench r24 half-cell run peaks at 1545.200 nm with drop power 0.72170. The public four-port Ansys file peaks at 1550.092 nm with drop power 0.71532. The neighboring peaks in the two spectra imply that recovering the central wavelength would require an additional 1.14–1.19 rad around the ring, equivalent to a distributed effective-index change of about +0.0144 to +0.0151. The short-wavelength local neighbor has an unsettled peak height. Its frequency spacing is included as a sensitivity check. [Measured spectra and phase budget](verification/ring-detuning-budget.json)

We independently solved the electromagnetic operator stored for the driven port in the Ansys project. The local Tidy3D sparse solver recovered the filed index of 1.93251649 within 1.2 × 10⁻⁸. Normalized transverse electric and magnetic field overlaps exceed 0.99999996. After collocating the native fields and reflecting the lower ports, all four common-grid monitor shapes agree. Applying the two transverse Maxwell curl equations directly to the original staggered E/H fields recovers the same index within 4.5 × 10⁻⁸. This checks the component axes, eigenvalue and field reconstruction for the straight lead. [Native-port reconstruction](verification/ring-filed-mode.json) · [Ansys project and reference spectrum](https://optics.ansys.com/hc/en-us/articles/360042800213-Ring-resonator-getting-started-Final-parameter-extraction)

| Change on the filed lead grid | Measured or derived change | Conditional central peak shift using published free spectral ranges |
| --- | ---: | ---: |
| Workbench area mixture to filed material tensor, same bulk indices | +0.003898 in lead index | +1.27 to +1.31 nm |
| Fixed silicon/oxide indices to filed bulk indices, same area mixture | −0.003072 in lead index | −1.00 to −1.03 nm |
| Fixed-bulk area mixture to filed tensor, net | +0.000825 in lead index | +0.27 to +0.28 nm |
| Circle to filed cubic centerline | +0.742 nm in perimeter | +0.024 to +0.025 nm |

Replacing only the physical corner entries of the three staggered material components accounts for 99.81% of the same-grid mixture difference. Replacing only all other entries changes the index by less than 0.000008. Each group was selected geometrically before solving either hybrid. Transferring a straight-lead index shift into a curved, bus-loaded resonator remains an assumption. Neither vendor attachment supplies a common originating run ID, and the separate published Tidy3D ring uses another radius and stack. [Corner experiment](verification/ring-source-corners.json) · [Preregistered decision](verification/ring-corner-substitution-protocol.json) · [Tidy3D microring benchmark](https://www.flexcompute.com/tidy3d/examples/notebooks/RingResonator/)

A separate lower-arc intervention tests whether an unchanged upper half can predict a new illumination. With a 2.4 µm raised-cosine core-index reduction of 0.18, the straight guide passed all nine wavelengths. At 1545.675 nm the isolated bend acquired −0.829 rad, added 0.04126 in reflected amplitude, and changed normalized off-guide power by 0.02161. The last two exceeded the registered 0.035 and 0.020 limits at all nine wavelengths. Four native GPU acquisitions preserve the raw E/H hashes, mesh dimensions, step counts and CUDA-event times. [Fixture measurements and hardware timings](verification/ring-smooth-control.json) · [Fixture geometry and acceptance criteria](verification/ring-smooth-control-protocol.json)

Halving the imposed index change to 0.09 passed every straight and bend check at all nine wavelengths. At 1545.675 nm the bend phase changed by −0.402 rad, with added reflected amplitude 0.02167 and off-guide power change 0.00335. Its two new GPU runs used 41.79 and 60.54 CUDA seconds. An independent set of 27 Tidy3D local eigensolves on the filed transverse material grid then checked whether curvature amplifies the material difference. Keeping the apertures fixed and reversing the bend direction bounded the fixed-bulk-to-filed result at +0.24 to +0.48 nm under the loaded spectral slopes. [Weaker fixture results](verification/ring-gentle-control.json) · [Isolated bent-mode result](verification/ring-bent-operator.json)

The two full smooth-section runs each evolved 3,601,360 cells for 111,966 steps on the RTX 3080 Ti Laptop GPU, taking 900.286 s with the upper bus and 982.365 s without it. Both upper operators passed every held-out field, passivity, direction, residual, phase and aperture criterion at 1544.775, 1545.000 and 1545.675 nm. Five of nine loaded-bus tests passed individually; three bare tests passed. At 1545.675 nm the independent input-angle sines were 0.197 and 0.259, and maximum held-out complex errors were 0.00318 and 0.02479. The added east-side return amplitude was 0.002790, below the measured 0.07438 detection threshold. The bare return was also below threshold. All three jointly eligible wavelengths retain an unresolved attribution, even where the upper system predicts the measured field. The two training launches are unchanged and their original matrices reproduced. [Two native closed holdouts, weak-return floors and timing](verification/ring-phase-holdout.json)

An independently computed discrete Yee propagation constant reproduces both archived straight-guide GPU runs. At 1548.387 nm the r24 continuous-axis eigenmode has index 1.90582427. Including both temporal and axial discretization gives 1.91238955, compared with 1.91238936 measured from the native two-plane phase. Maximum errors across five wavelengths, three time windows and two transverse apertures were 1.34 × 10⁻⁶ at r20 and 5.75 × 10⁻⁷ at r24. The same frozen-material calculation on the Ansys port grid predicts 1.93978 to 1.94173 at two timestep endpoints. The difference in the axial/time correction between the filed grid and r24 is only 0.00069 to 0.00265 in effective index. The complete straight-guide phase difference would overpredict the 4.892 nm ring shift. The actual vendor timestep and the loaded cavity phase remain unverified. [Discrete equations, native phases and numerical controls](verification/ring-yee-phase.json)

## Complementary bends and ring phase

The GPU experiment sends a guided mode through 90° and 270° bends having the same radius, wall profile and two terminal transitions. The ratio of the two measured complex transmissions gives the incremental phase over a nominal half-circle. Independent straight guides determine the phase acquired in their leads. Repeating the calculation on two meshes tests how much of a modeled ring resonance can move as the discretization changes. Both commercial examples specify the geometry. The isolated complex bend transmissions in this comparison come from the local FDTDX runs. [Native fields, masks and uncertainty definitions](verification/differential-bend.json.gz) · [Geometry and terminal checks](verification/differential-bend-geometry.json.gz) · [Historical source traces](verification/differential-bend-historical-source.json.gz)

| 1550 nm, 24 minus 20 cells/µm | Half-circle Δphase | Straight contribution | Residual | Conditional full-ring shift |
| --- | ---: | ---: | ---: | ---: |
| Ansys cross-section, R = 3.1 µm | −0.0964 rad | −0.5877 rad | +0.4912 rad | −0.842 to −0.801 nm |
| Tidy3D cross-section, R = 5.0 µm | +0.7173 rad | +0.7834 rad | −0.0661 rad | +4.070 to +4.082 nm |

The Ansys total falls just inside the 0.10 rad phase tolerance at 1550 nm because two substantially larger contributions cancel. The Tidy3D case exceeds that tolerance. The residual contains all phase effects beyond the matched straight propagation, including remaining transition, termination and mesh errors. The shift estimate assumes a full round trip formed by two identical differential arcs with no buses. Its interval spans the observed changes with acquisition duration, termination placement and measured group delay. A loaded cavity also has coupling phase. The four-panel plot uses shading for the phase and wavelength limits and dots for locally unqualified phase samples. [Figure inputs and checksum](verification/differential-bend-figure.json)

From the repository root, the checked paths for reproducing the figure are

```bash
PYTHONPATH=. .venv/bin/python scripts/store_verification_spectra.py bend
PYTHONPATH=. .local/meep-conda/bin/python scripts/plot_differential_bend.py \
  --output datasets/calibration-figures/differential-bend.png
```

The calibrated spectra are local scientific data. A fresh checkout can rebuild them using the native-acquisition and reduction commands recorded under `portable_spectra` in the measurement receipt with the local GPU and controller Python executables. The two official Ansys inputs for a full loaded-ring comparison can be fetched and independently checked with the following command. Supplying `--verify-only` checks an existing pair entirely offline. [Ansys FDTD parameter extraction](https://optics.ansys.com/hc/en-us/articles/360042800213-Ring-resonator-getting-started-Final-parameter-extraction)

```bash
python3 scripts/prepare_loaded_ring_references.py datasets/loaded-ring-x-registration-preflight
```

The exact native source archives can also be recovered from tracked Git history, including the files that were being developed at acquisition time. These commands reconstruct their complete bytes offline from the identified commits. They validate every archive against the SHA-256 from its physical acquisition and preserve any existing file. Add `--verify-only` for a read-only reconstruction check. [Exact source members and revisions](verification/ring-source-locator.json)

```bash
python3 scripts/restore_ring_numerics.py loaded-ring
python3 scripts/restore_ring_numerics.py circulation
```

For an independent repeat of the full ring, use the FDTDX CUDA Python executable from the registered solver installation in `FDTDX_GPU_PYTHON`. A fresh working directory isolates the repeat and preserves native failures. The campaign measures the GPU memory reserve, acquires four straight references and six devices, then reduces their complex data. Choose a timezone-qualified cutoff for any additional duration check. The ten primary acquisitions always run.

```bash
root=$(pwd -P)
mkdir -p "$root/datasets"
replay=$(mktemp -d "$root/datasets/ring-repeat.XXXXXXXX")
python3 scripts/restore_ring_numerics.py loaded-ring --output "$replay/registered-numerics.zip"
python3 -m zipfile -e "$replay/registered-numerics.zip" "$replay/source"
python3 scripts/prepare_loaded_ring_references.py "$replay/public"
(
  cd "$replay/source"
  PYTHONPATH=. "$root/.venv/bin/python" scripts/run_loaded_ring_x_registration.py \
    --data "$replay/native" --public "$replay/public" --worker "${FDTDX_GPU_PYTHON:?set an absolute solver Python path}" \
    --output "$replay/measurement.json" --spectra "$replay/spectra.npz" \
    --memory-plan "$replay/fresh-memory.json" \
    --extension-cutoff-utc "${RING_EXTENSION_CUTOFF:?set the UTC end of the optional duration check}"
)
```

## Full three-dimensional ring against Ansys

The measured 3D device has a 3.1 µm radius, two 100 nm bus gaps, a 400 × 180 nm silicon core, silica below and air above. It uses a fixed refractive index over the band. Each component of the local four-port comparison uses the same central TE port profile across frequency as the filed Ansys FDTD example. The native fields and the published port plane locations determine the comparison. [Ansys source project and four-port data](https://optics.ansys.com/hc/en-us/articles/360042800213-Ring-resonator-getting-started-Final-parameter-extraction) · [Physics, controls and limits](verification/loaded-ring-x-registration-protocol.json)

Resampling the *same* archived unshifted fields at 0.025 nm raised the 20 and 24 cells/µm peak estimates by 0.02762 and 0.02213 in absolute power. Repeating both full devices with a longer source cutoff changed the two matched-grid peak heights by only −0.0000234 and −0.0000230. The new peaks were 0.690236 at 1545.675 nm and 0.592387 at 1544.775 nm using the local wavelength-dependent port profiles. The sample spacing sets the peak-location precision; the actual time record sets frequency resolution. [Matched old and new spectra](verification/loaded-ring-sampling-control.json)

Independently measured open 90° and 270° bends predicted a −0.880 to −0.863 nm change between the two meshes at the coarse ring's measured resonance. The new loaded-ring spectrum moved −0.900 nm. Allowing a smooth maximum anywhere between its two adjacent lower samples and repeating with both coarser interpolation grids gave a measured-minus-predicted interval of −0.087 to +0.031 nm. The data cannot resolve a separate coupling-phase contribution on that scale. The half-circle phase change exceeded the 0.10 rad mesh limit at both peak brackets. This phase comparison gives no estimate of the drop height. [Signed phase roots and matching material tensors](verification/loaded-ring-arc-phase.json)

The device and both straight buses kept their physical dimensions while the ring center moved horizontally by zero, plus half a cell or minus half a cell. The two half-cell positions differ by one complete lattice step. Their power differences stayed within 0.01 on every jointly qualified bin at both meshes. Their plane-corrected phases agreed within 0.05 rad everywhere the corresponding phase controls resolved them. Moving from zero to half a cell changed the measured peak height in opposite directions on the two meshes. The ten stages used 7,723.02 s of native CUDA integration and 8,314.90 s of worker wall time. Each 20 cells/µm full ring advanced 3,601,360 cells for 111,966 steps. Each 24 cells/µm full ring advanced 6,250,272 cells for 134,360 steps. [Native timing, spectra, phase masks and resource records](verification/loaded-ring-x-registration.json)

| Design and horizontal displacement | Central drop peak (nm) | Peak drop power | Loaded Q from half-height width |
| --- | ---: | ---: | ---: |
| Ansys FDTD, published samples | 1550.092 | 0.71532 | 1091.1 |
| FDTDX 20 cells/µm, zero | 1545.675 | 0.69024 | 932.7 |
| FDTDX 20 cells/µm, +½ / −½ | 1545.075 / 1545.075 | 0.64325 / 0.64323 | 883.9 / 883.9 |
| FDTDX 24 cells/µm, zero | 1544.775 | 0.59239 | 834.6 |
| FDTDX 24 cells/µm, +½ / −½ | 1545.200 / 1545.200 | 0.72170 / 0.72171 | 999.6 / 999.6 |

The detailed local peaks in this table use wavelength-dependent port profiles and 0.025 nm spectral sampling. The commercial comparison uses its filed central TE profile at each physical port. At the exact published peak wavelength the six local results yielded 0.01758–0.02555 drop power. At their respective local peaks the reflected and upper add-port powers each ranged from about 0.035 to 0.092, compared with 0.00101 and 0.00110 at the Ansys peak. The local uncollected fraction was 0.172–0.205, compared with 0.246 for the corresponding Ansys measurement. This fraction includes radiation, other modes and numerical imbalance. No local case passed the absolute drop-phase comparison against the Ansys file. These full-device cases use the Ansys geometry. The independent Tidy3D geometry has its own bend results above. [All four ports, physical planes and fixed-profile controls](verification/loaded-ring-x-registration.json)

All six frequency-domain linewidth estimates passed their sampling and duration tests. The post-source field measurements failed the independent free-decay and held-out single-pole criteria in all six cases. The reported Q values describe the measured spectral widths. The data leave the intrinsic and external decay rates unresolved. [Independent multi-probe pole fits](verification/loaded-ring-poles.json) · [Held-out decay-window results](https://github.com/srinjoyganguly/IsoPhotonIX/blob/baffd4cd5c2736ecd732225358d3d4c6f55fbca9/docs/verification/loaded-ring-holdout.json)

A separate calculation tested whether the angular pattern of the sampled ring walls explains the opposing-port trend. A straight-guide phase measurement near 1545.675 nm gave an approximate azimuthal order of 24. The test therefore measured angular order 48, with neighboring orders as controls, on the same six native tensors. Shifting by half a cell increased the measured sum of reflected and upper-add power by a factor of 1.42 at 20 cells/µm and reduced it to 0.383 at 24 cells/µm. The core-area harmonic decreased on both meshes, while a radial test field projected through the full reciprocal material operator increased on both. Both radial weights gave the same disagreement. The numerical quadrature, integer translation and square-symmetry checks all passed. The registered geometry-only explanation failed. A physical boundary-shift calculation requires both eigenfields at the silicon interface, including their continuous tangential electric and normal displacement components, plus a specified boundary displacement. Equations 11–12 of Johnson et al. give the corresponding first-order coupling integral. The local numerical wall operator also needs propagation checks. [Boundary perturbation theory](https://doi.org/10.1103/PhysRevE.65.066611) · [Registered angular test](verification/ring-wall-angular-protocol.json) · [Angular harmonics and numerical limits](verification/ring-wall-angular.json.gz) · [Measured ordering and squared proxies](verification/ring-wall-angular-figure.json)

With the local numerical archive and the two verified public Ansys inputs in place, regenerate both figures from the repository root. The first figure shows the registration controls, complete drop shape and linewidth. The second accounts for the four guided outputs at each device's own peak. [Registration figure provenance](verification/loaded-ring-registration-figure.json) · [Four-port figure provenance](verification/loaded-ring-port-budget-figure.json)

```bash
PYTHONPATH=. .venv/bin/python scripts/store_verification_spectra.py loaded-ring
PYTHONPATH=. .local/meep-conda/bin/python scripts/plot_loaded_ring_registration.py \
  --public datasets/loaded-ring-x-registration-preflight \
  --output datasets/calibration-figures/loaded-ring-registration.png \
  --budget-output datasets/calibration-figures/loaded-ring-port-budget.png
PYTHONPATH=. .local/meep-conda/bin/python scripts/plot_ring_wall_angular.py \
  --output datasets/calibration-figures/ring-wall-angular.png
```

## Light circulating inside the simulated ring

The lower-left input excites the unshifted 20 cells/µm ring. Six additional launches through matched straight guides and open half-rings define the two possible propagation directions at the east and west walls. At three planes on each wall the native solver records the tangential electric and magnetic fields, colocated in space and time. Their complex cross product gives a signed power flow along the laboratory y axis. The two outer planes supply the direction fit. The measured central plane checks its spatial prediction. Separate electric-only and magnetic-only phase fits test whether the answer depends on the power-overlap method. [Native geometry and physical tests](verification/loaded-ring-direction-protocol.json) · [Independent longitudinal checks](verification/ring-circulation-longitudinal-protocol.json) · [FDTDX 0.6.2 Yee interpolation](https://github.com/ymahlau/fdtdx/blob/v0.6.2/src/fdtdx/core/physics/curl.py#L9-L48)

At the local drop peak, 1545.675 nm, the opposite circulating share was **4.56% at the east wall and 5.46% at the west wall**. Here the denominator is the sum of the two fitted traveling-state powers. Independent electric-only fits gave 4.69% and 5.60%, and magnetic-only fits gave 4.62% and 5.53%. Direct signed y flux divided by incident guided power was +4.680 and −3.851. Local circulating power can exceed injected power through resonant buildup. Across the nine registered wavelengths, both walls cleared the magnitude and control thresholds at 1545.675 and 1546.5 nm. Only the west wall cleared them at 1545.0 nm. At the filed Ansys peak, neither wall cleared them. The new observation preserved the external time traces exactly and reproduced all four external powers. This resolves two-direction propagation near the shifted local resonance. The measurements leave its scattering location open. [Frequency-resolved signed fields, nulls, masks and timings](verification/loaded-ring-direction.json.gz) · [Independent electric and magnetic fits](https://github.com/srinjoyganguly/IsoPhotonIX/blob/baffd4cd5c2736ecd732225358d3d4c6f55fbca9/docs/verification/ring-circulation-longitudinal.json) · [Reviewed signed flux maps](verification/loaded-ring-direction-figure.json)

Seven stages took 1,259.26 CUDA-event seconds and 1,413.90 s of native worker wall time. The monitored full ring alone took 906.57 CUDA s for 3,601,360 cells and 111,966 steps (444.78 million cell-steps per elapsed CUDA second). Whole-board memory use peaked at 4,946 MiB among 189 telemetry samples. Four independently excited open half-rings had worst external return power 0.001275 across the nine wavelengths. All 216 singly driven curved-field checks against the straight basis passed, including both aperture sizes. The comparisons give a measured numerical floor for the direction estimates.

The commands below use the exact source archive restored above, the independent geometry certificate and the completed unshifted ring and its two native bus references. Set `RING_BASELINE` to their directory. The first command runs six references and one full device on the selected NVIDIA worker, with one physical acquisition at a time. The following commands read the saved fields on the CPU. The output figure displays the signed interior power density and the spatial prediction error.

```bash
dir=datasets/loaded-ring-direction
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python scripts/run_ring_direction_campaign.py --data "$dir" \
  --worker "${FDTDX_GPU_PYTHON:?set an absolute solver Python path}" \
  --geometry docs/verification/loaded-ring-direction-geometry.json \
  --frozen-sha256 47478adcb660c9f4af4e962b2310a78410c0f4b9175e47b2a0b799b0c49053d4
JAX_PLATFORMS=cpu "$FDTDX_GPU_PYTHON" scripts/loaded_ring_direction_analysis.py \
  --data "$dir" --baseline "${RING_BASELINE:?set the completed native ring directory}" \
  --outdir "$dir" --receipt "$dir/measurement.json"
JAX_PLATFORMS=cpu "$FDTDX_GPU_PYTHON" scripts/check_ring_circulation_longitudinal.py \
  --data "$dir" --primary "$dir/measurement.json" --detailed "$dir/directional-analysis.json" \
  --output "$dir/longitudinal.json"
.local/meep-conda/bin/python scripts/plot_loaded_ring_direction.py --data "$dir" \
  --baseline "$RING_BASELINE" --receipt "$dir/measurement.json" \
  --output datasets/calibration-figures/loaded-ring-direction.png
```

### Open semicircle and closed-ring tangent planes

The earlier Ansys and Tidy3D open-semicircle experiments placed their input on a straight extension at y = +0.75 µm. Pairing the isolated semicircle and its bus-loaded counterpart on that same input changed complex reflection magnitude by 0.00040–0.00421 across the 45 available wavelength/mesh/duration combinations. Every change was below its registered three-times-error threshold of 0.015–0.0686. A separate reduction reproduced all ten original 1550 nm complex coefficients to 4.60 × 10⁻¹⁷. At y = +0.75 µm the recorded material crosses the straight extension, while the full ring continues to curve. Its return therefore includes the straight-to-bend transition. The closed-ring experiment measures the curved fields at y = 0 to compare an upper half with and without its bus. [Matched open-semiring data and plane comparison](verification/open-ring-return-intervention.json) · [Prerecorded eligibility tests](verification/open-ring-return-intervention-protocol.json)

### Closed-ring upper section and 100 nm bus intervention

Five further full-height NVIDIA runs at 20 cells/µm measured the upper semicircle with its 100 nm bus gap and with the upper bus removed. Lower-left and lower-right launches separately illuminated each geometry. Two additional launches included a lower-arc notch to test predictions against a different incoming field. The original two-bus lower-left run supplied the sixth dataset. East and west y = 0 planes use the same signed curved-guide reference states throughout. Both incoming directions point along +y. All nine dielectric tensor rows and four reciprocal links were compared on both mirrored source apertures and their halos, covering 563,160 values. The five new stages took **4,329.61 CUDA-event seconds** and **4,481.87 native worker seconds**. The experiment used the Ansys geometry. The available Tidy3D comparison in the preceding section uses the open semicircle and external leg. [Predeclared experiment](verification/ring-upper-response-protocol.json) · [Mirrored source checks](verification/ring-upper-source-halos.json) · [Native matrices, signed phases, gates and timings](verification/ring-upper-response.json.gz)

**None of the nine wavelengths qualified for attribution of the closed-ring return.** In the two-bus case the projected held-out return agreed within 0.0243 per unit incident tangent amplitude. The east cut still missed **25.9–41.6%** of the measured combined tangential E/H field. Removing the upper bus gave a similar **26.4–42.5%** error. Every unnotched drive stayed below 4.83% over both cuts, all wavelengths, both apertures and all three time windows. The bus-absent estimates also failed four power-variation checks, three complex-variation checks, two held-out prediction checks and one signed passivity check. At the local drop peak of 1545.675 nm the projected magnitude of the bus-induced change in the east return was **0.00279**, against a **0.0580** detection threshold. Decomposing the actual two-bus lower-left drive gave component magnitudes 0.0171 from same-side return and 0.1964 from propagation from the opposite cut. All 108 drive/side/wavelength interpretations retain their unqualified status. [Coherent return paths and fixed-input counterfactual](verification/ring-loaded-return-paths.json.gz) · [Projected response figure](verification/ring-upper-response-figure.json)

At 1545.675 nm the east electric-field residual was **45.6%** of the measured electric norm and the magnetic residual **15.9%**. Of the squared electric residual, **68.2%** lay in silica below the core and **1.6%** inside the silicon. The corresponding magnetic fractions were 65.4% and 17.0%. The missing signed flux was +0.08655 per unit total fitted traveling-state power. Direct residual-field flux contributed +0.08748 and coherent interference −0.00093. With the upper bus removed, the corresponding contributions were +0.08383 and −0.00089. Across the full registered window and aperture set, the two east residual maps had normalized complex overlap above **0.99963** in E and **0.99977** in H. The same lower perturbation excites a nearly identical spatial pattern in both upper geometries. These samples cannot distinguish substrate radiation from another unmeasured field. A stronger follow-up would first qualify a smooth lower phase section for low reflection, low off-guide flux and adequate independent illumination, then repeat the held-out upper-field test. [Residual spectra and region-wise signed measurements](verification/ring-notch-residual.json) · [East/west native residual maps](verification/ring-notch-residual-figure.json)

The timing CSV combines the original 22 distinct ring acquisitions with the new phase-section stages. Matched native references reused by the second profile are counted once. It records CUDA-event, host and compilation times separately and leaves kernel-active time empty where it was unavailable. Regenerate it with `python3 scripts/export_ring_gpu_timings.py`. [Per-stage GPU timing CSV](verification/ring-gpu-acquisitions.csv)

To reproduce these measurements, use a checkout containing the registered Git history, the previous signed-direction data and the unshifted native ring references. The acquisition command reconstructs its frozen source and resumes verified stages. The remaining commands read the completed native fields on the CPU. The large diagnostic tables and original plots stay in the selected local data directories.

```sh
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
dir=datasets/ring-upper-response
prior=datasets/loaded-ring-direction
cert=docs/verification/ring-upper-response-geometry.json
.venv/bin/python scripts/run_ring_upper_response.py run --data "$dir" \
  --source-commit 6d1d3d26d65c036a3c500977939f9b442cba9b2e \
  --expected-sha256 ff4591387409c9c5f7a06b7bc5aa1e59980002eeaa4bdac9da991ffd099e3cd6 \
  --worker "${FDTDX_GPU_PYTHON:?set an absolute solver Python path}" --certificate "$cert"
export JAX_PLATFORMS=cpu
"$FDTDX_GPU_PYTHON" scripts/qualify_ring_upper_response.py --data "$dir" --prior "$prior" \
  --baseline "${RING_BASELINE:?set the completed native ring directory}" --certificate "$cert" --output "$dir/network.json"
"$FDTDX_GPU_PYTHON" scripts/qualify_ring_loaded_paths.py --receipt "$dir/network.json" \
  --detail "$dir/upper-network-per-fit.json" --output "$dir/paths.json" --raw "$dir/upper-paths-per-fit.json"
"$FDTDX_GPU_PYTHON" scripts/localize_upper_ring_residual.py --data "$dir" --prior "$prior" \
  --baseline "$RING_BASELINE" --certificate "$cert" --receipt "$dir/network.json" --output "$dir/residual.json"
.local/meep-conda/bin/python scripts/plot_ring_upper_response.py --receipt "$dir/network.json" \
  --output datasets/calibration-figures/ring-upper-response.png
.local/meep-conda/bin/python scripts/plot_upper_residual.py --receipt "$dir/residual.json" --data "$dir" \
  --output datasets/calibration-figures/ring-notch-residual.png
```

## Planar Meep ring add/drop filter

The Meep model propagates a planar magnetic Hz field. It uses the published lateral ring and bus layout, and evaluates the symmetric vertical slab's fundamental TE index at 1.55 µm from the declared core thickness. The in-plane solver holds that index fixed over the sweep. This removes vertical radiation and vertical index dispersion. Those omissions matter for both free spectral range (FSR) and linewidth. An independent finite-height MPB strip calculation reports the straight-guide group-delay estimate λ²/(2πR n_g). This estimate also omits bend and coupling phase. Its value is kept separate from the measured ring spectrum.

A pulse excites the lower left bus. A device simulation and a matched straight two-bus reference record synchronized Ey and Hz profiles on all four physical sections. The discrete Fourier transform and electric/magnetic overlap with the outgoing and incoming slab profiles yield directional amplitudes. The incident amplitude comes from the straight reference. The report includes the four complex outgoing coefficients for that launch, the straight-through control, missing port power, an 80%-duration comparison, and isolated mesh, PML, clearance and aperture controls. All port powers use the same physical normalization. Complex amplitudes use a positive-real Ey anchor in either direction of travel. In the negative-x mode Hz and Ey carry opposite signs. A normal-incidence dielectric-interface control compares the reflected phase against independent Ey field subtraction and the Fresnel prediction. Loaded linewidth Q is supplied only when the half-height span covers four spectral samples and at least twice the post-source finite-window frequency interval. Closer peaks keep their wavelength and power while Q is withheld. Adjacent peaks nearest the band center define the local FSR. The arrays retain the reference and device amplitudes, early-cut result and measured time trace on the ring.

**Bare ring in three dimensions.** A separate full-vector finite-height Maxwell calculation keeps the radial and vertical dimensions of the ring. Cylindrical symmetry represents angular variation as exp(i m φ) and excludes both bus guides. A finite-height straight-strip mode selects the initial angular order. The search measures neighboring orders across the target wavelength. An Er pulse excites the ring and two disjoint post-source Harminv windows independently extract the pole. The raw archive contains both Er and Ez, the observation times, pole error, polarization checks, a late-time correlation between the inner and outer radial probes, mesh comparison, and boundary sensitivity. The comparison pairs a measured *bare* ring FSR with a published *bus-loaded* FSR. Bus-loaded linewidth and through/drop power require the loaded geometry. [Meep cylindrical-coordinate formulation](https://meep.readthedocs.io/en/latest/Python_Tutorials/Cylindrical_Coordinates/)

**Ansys Lumerical.** The 3.1 µm ring has 0.40 µm wide, 0.18 µm high guides and a 0.10 µm gap. The public 3D FDTD text attachment tabulates 500 samples per scattering entry. For the port-1 drive, the magnitude squared of S21 gives drop power. The principal peaks in that attachment occur near 1.52464, 1.55009 and 1.57724 µm. The shortest-wavelength resonance also has a weaker split partner. These measured values and the raw attachment SHA are the external reference. The 25.6 nm value in the design tutorial is a target. The physical 3D guide has an oxide substrate and upper air, with a dispersive commercial silicon model. The supplementary finite-height mode estimate uses those cladding indices and a constant silicon index of 3.48. [Ansys device and exported matrix](https://optics.ansys.com/hc/en-us/articles/360042800213-Ring-resonator-getting-started-Final-parameter-extraction) · [Published numeric file](https://optics.ansys.com/hc/en-us/article_attachments/50334805245587)

**Tidy3D.** The 5 µm ring has 0.43 µm wide, 0.22 µm high guides, a 0.10 µm gap and oxide above and below. Local and published guide dimensions agree. The vendor used 3D dispersive materials, guided-mode monitors and a 30 ps recording. The external wavelengths are digitized from the full published spectrum with about 0.25 nm readout uncertainty per peak. On the pinned notebook's 574 × 432 spectrum, columns 91 and 542 correspond to 1.50 and 1.60 µm. The trough columns 147, 223, 303, 383 and 465 coincide with the plotted drop maxima. The report gives the pixel calibration, source hashes and wavelength values. The original image and notebook are excluded from the package. [Tidy3D ring example](https://www.flexcompute.com/tidy3d/examples/notebooks/RingResonator/) · [Pinned plot notebook](https://github.com/flexcompute/tidy3d-notebooks/blob/18fd47f8bd87ad89582b507c20bf4997f79d55c0/RingResonator.ipynb)

A trial with an auxiliary low-frequency Lorentz pole to fit the vertical effective-index slope yielded nonphysical output powers. It was rejected. A finite-height full-ring simulation *including both buses* is still required before comparing 3D drop efficiency or loaded Q as equivalent models.

## Grating radiation and fiber-like excitation

The Meep model resolves the finite silicon thickness, grooves, top oxide, BOX and silicon substrate in the x–z cross section. It is invariant across the lateral aperture. A straight reference measures the power of a TE0 guided launch. Four flux planes enclose the grating. The upper and lower planes report radiated fractions and the end planes collect all power leaving the sides. Their sum measures the power-balance error. Each wavelength is marked separately if that sum differs from unity by 0.04 or more. The separate Gaussian curve flags bins with less than 1% of peak reference power or a coupled fraction above 1.02. To qualify the illuminated band, all its bins and the central wavelength must pass, with at least 80% of the acquired frequencies usable. Weak edge samples remain marked in the output. Lateral-plane power can include nonguided radiation. A separate homogeneous-air reference measures the incoming downward Gaussian flux. The grating's negative-x fundamental modal power divided by that reference gives beam-to-guide efficiency. Upper-half-space flux and Gaussian coupling are different observables.

**Tidy3D.** Its 2D uniform grating uses 20 periods of 0.620 µm at 80% fill, 0.260 µm silicon with a 0.160 µm etch, 2.0 µm BOX and a top oxide ending at height 0.680 µm. The 14.5° beam has 5.4 µm waist radius centered at x = 3.6 µm. Its published optimized 2D coupling is 56.23% at 1.55 µm. The local model preserves these physical parameters and the published nondispersive indices 3.47 and 1.44. The finite source, calibration plane, lateral clearance and grid differ. A supplemental run uses the notebook’s shorter computational box, clips the Gaussian to the non-PML part of that box while retaining its optical axis, and places the output monitor at the notebook’s x coordinate. Its assumed uniform-grid absorber thickness is recorded separately. The vendor's full 3D grating includes a finite width and a 50 µm access taper, and reports about −4 dB. The separate slab-mode first-order pitch estimate gives 607.541 nm versus the tutorial’s rounded 608 nm seed. [Published geometry, normalization and 2D result](https://www.flexcompute.com/tidy3d/examples/notebooks/GratingCoupler/)

**Ansys Lumerical.** Its separate 1.310 µm grating is 50 µm long, has 0.500 µm pitch, 50% fill, a 0.030 µm etch and a 0.200 µm silicon film. The public FSP confirms these dimensions and a nominal silicon index of 3.4993. The measured published maximum is 55.7% at 13.9°. The reconstruction uses the published 13 µm source-position estimate and a 17.3 µm Gaussian waist within the article's quoted range. The article-based reconstruction uses oxide index 1.447. The separate project-source control uses the FSP’s constant material indices of 3.4993 and 1.44. The filed geometry also includes a final 0.25 µm etched interval between the last tooth and the output guide. Its 0.70 µm BOX lies above the silicon substrate, and the upper oxide ends 0.90 µm above the grating base. The base lies at global y = −1.3 µm. The source center (14.8, 2.0) µm therefore lies 3.3 µm above that base. The FSP records width parameter w0 = 17.288 µm, lensZ0 = −3.2 µm and an incidence angle of 13.9°. The local Gaussian places its waist 3.2 µm downstream along the optical axis. This maps the reported focal displacement into a 2D Gaussian approximation to the vendor’s thin-lens profile. Both models use a finite 67.5 µm local injection line and an independently measured empty-air reference. The analytical slab effective-index weighting gives 2.86341 versus the article’s phase-matching value of approximately 2.86. [Ansys broadband grating](https://optics.ansys.com/hc/en-us/articles/360042304774-Broadband-grating-coupler-2D) · [Published project](https://optics.ansys.com/hc/en-us/article_attachments/360057295433)

Figure 6 gives a second external check for Ansys. Seven wavelengths from 1298 to 1323 nm are read from the blue broadband-direct curve. On the 909 × 601 published plot, columns 43 and 868 correspond to 1278 and 1338 nm. Rows 48 and 565 correspond to 53% and −2%. A roughly 0.4 percentage-point readout uncertainty covers the line width. The reference FWHM is about 16.66 nm. The local spectrum is interpolated onto the seven reference wavelengths. The vendor article reports a narrower band for a beam calculated at a single frequency, as used locally. The official script measures total power across its output aperture. The article and project-source controls use the fundamental-mode projection near the grating. A separate project-output control records both total left-going net flux and TE0 power at the FSP’s actual x = −40 µm, across its 1 µm aperture centered at the guide mid-height. Its longer time window accounts for propagation to that port. Its source spans the 104 µm lateral interval covered by the filed broadband monitor. The same empty-air reference calibrates both fractions. [Ansys acquisition script](https://optics.ansys.com/hc/en-us/article_attachments/360057295413) [Official figure](https://optics.ansys.com/hc/article_attachments/360057322053/broadband_coupler_wavelength_results.png)

The acquisition uses native Meep Gaussian beams, guided modes, Fourier-transformed flux and MPB projections. [Meep mode-decomposition tutorial](https://meep.readthedocs.io/en/latest/Python_Tutorials/Mode_Decomposition/) · [Meep Python reference](https://meep.readthedocs.io/en/latest/Python_User_Interface/)

## Numerical evidence

The Ansys lateral add/drop geometry at 28 cells/µm gives planar drop peaks at 1490.75, 1529.00 and 1569.25 nm, with drop fractions 0.9854, 0.9907 and 0.9928. Its near-center FSR of **40.25 nm** exceeds the published fully 3D loaded FSR of **25.4549 nm** by **14.7951 nm**. The forward amplitude measured in the device stays within 0.018% of its straight reference, with less than 0.000187 rad of phase difference. The independent Ey dielectric-step check at 64 cells/µm gives complex Fresnel errors below 0.00346 for either incidence direction. In the separate finite-height bare-ring model, the bracketing 48 cells/µm poles at 1538.3343 and 1565.2534 nm give **26.9191 nm**, **+1.4642 nm** relative to the loaded vendor FSR. The same orders moved by about 14 nm in absolute wavelength between the 36 and 48 cells/µm runs. A separately aligned 50 cells/µm mesh gives poles at 1527.3094 and 1554.1831 nm, spacing 26.8737 nm. The planar drop powers apply to the effective-index model. Finite-height loaded powers require the complete three-dimensional device. [Planar spectrum](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v011-ring-loaded-lumerical-fine.json) · [Original mode amplitudes and time samples](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v011-ring-loaded-lumerical-fine-arrays.npz) · [Electric phase control](verification/v011-ring-port-phase.json) · [Ansys aligned-mesh pair](verification/v011-ring-aligned-lumerical-r50.json)

For the Tidy3D ring, the bracketing bare-ring poles at 48 cells/µm are 1541.9829 and 1560.1256 nm, giving **18.1427 nm** versus the plotted **17.74 nm** loaded FSR. Although the spacing differs by only **+0.4027 nm**, these two absolute wavelengths moved by about **48 nm** from the same orders at 36 cells/µm. A separate 50 cells/µm mesh puts both vertical silicon faces on cell boundaries. It gives 1548.4905 and 1566.8784 nm, a spacing of **18.3879 nm**. At 100 cells/µm the same orders are 1561.0454 and 1579.6483 nm. Their spacing changes by +0.2150 nm to 18.6029 nm, while absolute positions change by +12.55 and +12.77 nm. Both frequencies now lie on the longer-wavelength side of 1550 nm. These data measure same-order mesh sensitivity; the 48-cell calculation supplies the pair that straddles the target for that mesh. The earlier 1000 µm/c planar loaded run failed its separate time-window and passivity criteria. Extending the fine mesh to 2500 µm/c qualified all 561 wavelengths, reduced the maximum last-window power change to 0.02706 and limited the four-port sum to 1.01087. Its planar FSR remains 23.50 nm versus 17.74 nm in the published 3D case. [Independent pole checks and shifts](verification/v011-ring-bare-fsr.json) · [Original finite-height field samples](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v011-ring-bare-fsr-arrays.npz) · [50-cell measurement](verification/v011-ring-aligned-tidy3d-r50.json) · [100-cell same-order control](verification/v011-ring-aligned-tidy3d-r100.json) · [Rejected shorter loaded-ring run](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v011-ring-loaded-tidy3d-short-fine.json)

The independent Python and Jupyter replays of the Ansys coarse planar ring agreed with the original complex arrays to maximum absolute differences of 7.16 × 10⁻¹⁵ and 1.21 × 10⁻¹². A separate replay of the public ZIP through its standard launcher and notebook also passed. The public notebook reproduced every raw byte of its archived reference, and the launcher’s worst difference was 2.57 × 10⁻¹². [Native program and notebook](verification/v011-ring-loaded-replays.json) · [Released ZIP verification](verification/v011-ring-release-replay.json)

The compact Tidy3D-sized grating measured **58.2341%** beam-to-guide coupling at 1550 nm, **+2.0041 percentage points** relative to 56.23%. The finely meshed, extended-box control measured **49.9851%** at the same wavelength, **−6.2449 points**. Its outgoing guide excitation sent **69.0448%** upward and **21.2992%** downward; the four enclosing fluxes summed to **100.4050%**. Extending the observation interval from 100 to 160 µm/c changed beam-to-guide coupling from 49.9851% to 49.9868%. The two domain results show that a source aperture and its boundary placement can matter considerably more than that time extension. A fresh Python replay and an executed Jupyter notebook reproduced the compact result, with a maximum difference of 1.71 × 10⁻¹¹ in the raw complex arrays. [Compact measurement](verification/v011-grating-compact-tidy3d.json) · [Raw reference](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v011-grating-compact-tidy3d-arrays.npz) · [Python and notebook replays](verification/v011-grating-compact-replays.json)

### Ansys grating at the filed output aperture

The published detector measures **total flux** at x = −40 µm across a 1 µm aperture. At 1310 nm, local Meep gives **46.0880%** on the 40 cells/µm mesh and **50.8593%** on the 60 cells/µm mesh, against **55.7%** from Lumerical. The finer direct measurement increases by **4.7714 percentage points** and remains **4.8407 points below** the published result. Both runs use the project-source material indices, offset, height, waist, exit trench, 104 µm source footprint, a separate empty-air reference and 300 µm/c of post-source observation. Mesh resolution is the only deliberate change within this pair. [Ansys example](https://optics.ansys.com/hc/en-us/articles/360042304774-Broadband-grating-coupler-2D) · [Vendor acquisition script](https://optics.ansys.com/hc/en-us/article_attachments/360057295413) · [40-cell direct receipt](verification/v011-grating-ansys-output-r40.json) · [60-cell direct receipt](verification/v011-grating-ansys-output-r60.json)

| Measured power | Cells/µm | At 1310 nm | Sampled peak at 1313.873 nm | Seven-point mean absolute difference |
|---|---:|---:|---:|---:|
| Total flux, filed x = −40 µm aperture | 40 | 46.0880% | 60.9513% | 15.01 points |
| Total flux, filed x = −40 µm aperture | 60 | 50.8593% | 62.1187% | 12.77 points |
| TE0, same filed aperture | 40 | 40.6774% | 53.8513% | 14.60 points |
| TE0, same filed aperture | 60 | 48.1152% | 58.7984% | 12.63 points |
| TE0, near grating at x = −1 µm | 40 | 49.3802% | 51.7805% | 7.96 points |
| TE0, near grating at x = −1 µm | 60 | 55.6168% | 61.0214% | 9.39 points |

All mean differences compare fractions of injected power against seven points on the **published broadband-direct curve**, with about 0.4 percentage-point plot-readout uncertainty. The total-flux rows use the published detector definition. The TE0 rows measure the portion projected into one mode; the near run also uses a 1.56 µm aperture, a 67.5 µm injection line and the shorter observation interval. Its **55.6168%** nominal value is 0.0832 points below 55.7%, whereas the 60-cell far detector measures **50.8593%**. On the direct curve the finer result is 22.84 points below the plotted value at 1303 nm and 18.01 points above at 1318 nm. All four mesh-and-domain runs qualify 19 of 21 beam frequencies. The sampled-peak wavelength has an adjacent-bin spacing of about 3.90 nm. [Near 40-cell spectrum](verification/v011-grating-ansys-project-r40.json) · [Near 60-cell spectrum](verification/v011-grating-ansys-project-r60.json) · [Raw far 40-cell arrays](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v011-grating-ansys-output-r40-arrays.npz) · [Raw far 60-cell arrays](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v011-grating-ansys-output-r60-arrays.npz)

The earlier article-based Ansys reconstruction uses approximate source conditions. At 28 cells/µm it measured **12.2820%** at 1310 nm with a **58.6282%** sampled peak at 1321.687 nm. At 40 cells/µm it measured **49.4175%** at 1310 nm with a **52.0825%** peak at 1313.873 nm. The mesh changed the nominal result by 37.14 points and the seven-point mean discrepancy fell from 32.50 to 8.26 points. This sensitivity matters for a 30 nm groove. [Article-based coarse receipt](verification/v011-grating-ansys-article-r28.json) · [Article-based fine receipt](verification/v011-grating-ansys-article-r40.json)

The independent MPB straight-strip estimates on an 80 cells/µm mesh with a 4 µm transverse span are 27.1687 nm for the Ansys geometry (group index 4.53996) and 18.2363 nm for the Tidy geometry (group index 4.19351). These straight-guide delay estimates differ from the aligned 50 cells/µm bare-ring measurements by 0.2950 nm and −0.1516 nm.

The complete grating campaign includes actual reference/device modal amplitudes and signed flux contours at 21 frequencies for each mesh, time, PML, domain and aperture control. In the 50 µm Ansys guide-launched case, 74.6149% goes upward, 21.3013% downward and the contour sums to 99.0610% at 1310 nm. Its original 150 µm/c measurement qualifies only 13 of 21 guide-flux frequencies. Extending observation to 300 µm/c qualifies all 19 adequately illuminated frequencies and lowers maximum contour imbalance from 0.27166 to 0.00699. The updated nominal upward, downward and total fractions are 74.7732%, 21.3513% and 100.6829%. [Complete grating measurements](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v011-grating.json) · [Original grating arrays](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v011-grating-arrays.npz) · [Tidy guided launch](verification/v011-grating-guided-tidy3d-r40.json) · [Ansys original window](verification/v011-grating-guided-lumerical-r40.json) · [Ansys longer window](verification/v011-grating-guided-lumerical-r40-long.json)

The complete ring campaign retains both vendors’ loaded spectra, the rejected short-time controls, PML/clearance/aperture changes, bare-ring poles at three meshes and four-port complex amplitudes. The checks qualify reference normalization, passivity and observation-window consistency. Absolute bare-ring wavelength convergence has a separate reported flag and remains unresolved for the non-aligned meshes. [Complete campaign](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v011-ring.json) · [Complete original arrays](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v011-ring-arrays.npz)

## Recover the exact GPU ring solver source

From a full clone of the published feature branch, run the following in the repository root. The first command reconstructs the original numerical program from 55 Git blobs and verifies the SHA-256 digest of the complete archive. The second prepares the half-cell vertical material variant. Neither command starts a simulation. Use a fresh local output directory.

```bash
mkdir -p ring-replay/r24
python -m scripts.recover_ring_baseline ring-replay/registered-numerics.zip
python -m scripts.ring_vertical_device prepare ring-replay/r24/frozen --baseline ring-replay/registered-numerics.zip
```

The expected archive hash is `72d6e742ba71a5ff2894090834aa81fb823a77a9753c238fc1a4746e19e611eb`. The complete replay command below rebuilds the public source, recomputes physical materials and port hashes, and writes a verification record into a fresh directory. It can prepare a 20- or 24-cell registered ring without any prior field files. For the independent 20-cell revised-wall experiment select `--wall matched`. Comparison to the commercial files remains optional and requires the credited publisher attachments. [Pinned source index](verification/ring-baseline-source-index.json) · [Physical material certificates](verification/ring-registered-material-certificates.json)

```bash
python -m scripts.replay_registered_ring prepare ring-run --mesh 20 --wall registered
python -m scripts.replay_registered_ring run ring-run --target nvidia
python -m scripts.replay_registered_ring export ring-code --mesh 20 --wall registered
```

Use the published FDTDX/JAX NVIDIA environment for the second command. It verifies an explicit NVIDIA target, measures current memory headroom, acquires fresh matched straight references and then evolves the full device. The two exports, `ring-code/ring.py` and `ring-code/ring.ipynb`, perform the same physical preparation and acquisition. The notebook also plots the measured drop spectrum. From a separate Jupyter kernel, set `ISOPHOTONIX_RING_PYTHON` to the native solver interpreter. When executing outside the checkout, set `ISOPHOTONIX_SOURCE` to its root. `ISOPHOTONIX_RING_OUTPUT` selects the output directory for either export. A complete, matching acquisition is verified and reused without GPU stepping. The output includes four signed complex transfers at native and common planes, power and phase masks, recorded ring-field traces, three time windows, peak positions and native timings.


## Reproduce the planar Meep studies locally

Run the programs with the managed Meep/MPB interpreter from the workbench source checkout and choose fresh output directories:

```bash
"$MEEP_PYTHON" scripts/calibrate_ring.py --output ring-results --checkpoint ring-checkpoints
"$MEEP_PYTHON" scripts/calibrate_grating.py --output grating-results --checkpoint grating-checkpoints
"$MEEP_PYTHON" scripts/calibrate_ring.py --isolated-only --output bare-ring-results
"$MEEP_PYTHON" scripts/check_ring_aligned_pole.py --case tidy3d --order 47 --resolution 50 --output tidy-bare-m47-r50
"$MEEP_PYTHON" scripts/calibrate_ring.py --loaded-case lumerical --profile fine --output lumerical-loaded-ring
"$MEEP_PYTHON" scripts/calibrate_grating.py --guide-only tidy3d --output upward-radiation-results
"$MEEP_PYTHON" scripts/calibrate_grating.py --guide-only lumerical --guide-duration 300 --output ansys-late-radiation-results
"$MEEP_PYTHON" scripts/calibrate_grating.py --beam-only tidy3d --vendor-box --output compact-grating-results
"$MEEP_PYTHON" scripts/calibrate_grating.py --beam-only lumerical --project-source --output project-grating-results
"$MEEP_PYTHON" scripts/calibrate_grating.py --beam-only lumerical --project-output --resolution 40 --output far-output-r40
"$MEEP_PYTHON" scripts/calibrate_grating.py --beam-only lumerical --project-output --resolution 60 --checkpoint far-output-checkpoints --output far-output-r60
```

For a long campaign, pass the same checkpoint directory after an interruption. Each grating stage, bare-ring pole or complete referenced planar-ring spectrum is written atomically and checked against its settings, numerical worker source, native solver versions, array hash and result hash before reuse. Interrupted stages are recomputed. `--loaded-case` selects one planar vendor ring with a straight reference. The default runs the full two-vendor ring campaign.

These Meep commands write the inputs, numerical comparisons and sensitivities to `report.json` and the measured arrays to `arrays.npz`. The full campaigns repeat independent excitations on several meshes and can require substantial CPU time. The NVIDIA measurements above have their own geometry, sources and verification receipts.

## Doubled-duration finite-height ring fields

The 24-cell curved-wall device ran for 268,728 Maxwell steps on 6,250,272 cells. The RTX 3080 Ti Laptop GPU recorded 3,659.481 elapsed CUDA seconds on the device calculation and 3,805.495 including both matched straight references. Every original 16,795-sample signed port and ring-probe prefix reproduced bit for bit. Blue, central and red drop powers settled to 0.83334, 0.65030 and 0.76718. The central peak remained 1551.7 nm. At the exact published 1550.092077 nm wavelength the native drop power was 0.11383 versus 0.71532. [.json native measurement](verification/ring-r24-duration.json) · [GPU acquisition ledger](verification/ring-gpu-acquisitions.csv) · [portable replay](verification/ring-r24-duration-replay.json).

![Measured long-time drop power and signed internal phases for two recovered temporal resonances](verification/ring-long-pole-identification.webp)

A single broad drop peak gave a 1.61839 nm half-power linewidth. Its spectral Q of 958.79 summarizes that line shape. Independently fitting three signed ring fields and both strong port fields found two frequencies in all 192 tested observation subsets, time windows, ranks and block depths. The separation spanned 0.4353–0.4608 nm. The shorter branch occupied 1551.4906–1551.4941 nm with fitted Q 1153–1157. The longer branch occupied 1551.9273–1551.9514 nm with fitted Q 1190–1224. All models predicted the five later signed fields within registered limits. For the second branch only one internal receiver cleared the preregistered floor. This leaves its spatial identity, the mechanism producing a counterpropagating mode, and the division of intrinsic and bus losses unresolved. [Omitted-observer and time-window checks](verification/ring-long-pole-identification.json) · [blind future response](verification/ring-long-pole-observed.json).

## Independent 28-cell ring refinement

A new 332 × 306 × 96 native grid gave central drop peaks of 1549.2, 1551.7 and 1546.4 nm across 20, 24 and 28 cells/µm. The two successive changes have opposite signs. The registered mesh test therefore rules out extrapolating this series. The 28-cell peak-drop power was 0.76994, up 0.11622 from the 24-cell run at equal duration. The acceptance limits were 0.30 nm and 0.02 power. The blue and red 28-cell peaks were 1519.8 nm (0.56145 power) and 1573.9 nm (0.62759). All three peak powers stayed within 0.008 across the three acquisition windows. [Independent 28-cell optical receipt](verification/ring-r28-device.json).

At the exact Ansys wavelength of 1550.092077 nm, 0.03298 of incident power reached the drop port versus the filed 0.71532. The measured through, return and other-bus forward powers were 0.96108, 0.00003074 and 0.00003074. The four port phases each failed the 0.10 rad criterion wherever the measured phase qualified for comparison. The separate Tidy3D geometry retains its own measured +2.99 nm central discrepancy and 240/241 stable wavelength bins. Its larger radius and different stack make it unsuitable as a phase reference for this device. The 28-cell device took 3,013.806 elapsed CUDA seconds for 156,753 steps over 9,752,832 cells, or 3,268.033 seconds including its two straight references. [Predeclared physical and numerical controls](verification/ring-r28-independent-protocol.json) · [native GPU ledger](verification/ring-gpu-acquisitions.csv).

Two straight buses independently isolate the mesh sensitivity of guided propagation. At each older ring peak, solving β_new(λ_new) = β_old(λ_old) directly on the measured straight transfers predicts a +0.239 nm central shift from 20 to 24 cells/µm and −9.408 nm from 24 to 28. The full ring shifts were +2.500 and −5.300 nm. Thus ordinary waveguide propagation itself shifts substantially on the finer mesh, and the propagation-only model misses the central loaded line by 2.261 and 4.108 nm. On the 24-to-28 jump the independently measured buses agreed on their prediction to 0.000001 nm. Neither this straight-guide test nor the loaded spectrum separates curvature, coupler phase and a change in the loaded line shape. [Measured propagation at all three meshes](verification/ring-three-mesh-guide-shifts.json).

A second independent calculation added the local phase of an isolated 3.1 µm-radius bend. Its signed field tracker followed the same mode for both bend orientations at two transverse aperture sizes. All six independent cross-sections matched the native permittivity within 7 × 10⁻⁷. The combined straight-plus-ideal-bend model predicted −9.80 to −8.85 nm for the central 24-to-28-cell displacement, with at most 0.0031 nm variation between crops; the full ring shifted −5.30 nm. The residual is at least 3.55 nm. These findings motivate physically isolating the Cartesian circular interface and coupled sections. They do not establish a unique scattering location or a material change. [Registered ideal-bend test](verification/ring-three-mesh-bend-protocol.json) · [tracked mode, both orientations and complete results](verification/ring-three-mesh-bend.json.gz).

In Studio, open **Help → Ring measurements**. **Native four-port spectra** lets you inspect drop, through, return or add power and common-plane phase for the four measured records. Choose the central or full spectral range, then use the wavelength slider or **Inspect filed wavelength**. The table retains the duration and accepted sample count of each run. Weak phase is blank wherever the original signal-floor or stability test excluded it. The downloadable gzip-compressed UTF-8 JSON stores the 1,003 wavelengths in nm, a per-run clock, and one array per quantity and physical port. A JSON null is an excluded measurement; finite samples are full-precision values from the signed native fields. [Lossless power and phase data](verification/ring-plotted-spectra.json.gz) · [browser checks](https://github.com/srinjoyganguly/IsoPhotonIX/blob/baffd4cd5c2736ecd732225358d3d4c6f55fbca9/docs/verification/ring-workbench-browser.json) · [headless Python and Jupyter replay](verification/ring-r28-replay.json).

Three existing signed Hz receivers also measured the first pulse on the loaded Cartesian ring. The direct bottom-to-top half-turn predicted −5.087 to −5.083 nm from 24 to 28 cells/µm, compared with the measured −5.300 nm resonance shift. At the previous mesh transition it predicted +2.095 to +2.105 nm versus +2.500 nm. Within the finer pair, the bottom-to-right quarter predicted −5.421 to −5.265 nm and the right-to-top quarter −4.901 to −4.752 nm when each phase was repeated around a hypothetical uniform loop. The finer result already appears in the first transit. The two quarters failed their 0.30 nm agreement limit. Two shifted short windows clipped more than the allowed 20% of pulse amplitude, and opposite traveling waves can reach the top receiver together. The evidence therefore leaves the source of scattering unresolved. [Preregistered signed arc-phase method](verification/ring-first-pass-arc-protocol.json) · [measured pulse windows and all acceptance decisions](verification/ring-first-pass-arc.json.gz).

## Does the peak survive a quarter-cell vertical translation?

At fixed radius, gap, clock and launch, moving the stack tests how accurately a mesh represents the same physical ring. We [specified the translation](verification/ring-quarter01.md) and recalculated both straight arms and the loaded device at each pitch. The following [native results](verification/ring-quarter01.json.gz) use 1,003 wavelength bins on the shared port planes. The last column uses the recorded Ansys wavelength of 1550.092077 nm and powers referred to the filed planes.

| Cells/µm | Half-cell peak (nm) | Quarter-cell peak (nm) | Quarter minus half (nm) | Quarter peak power | Power at filed wavelength |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 1551.7 | 1550.4 | −1.30 | 0.71117 | 0.61636 |
| 28 | 1546.4 | 1548.7 | +2.30 | 0.77291 | 0.16716 |

The mesh shift fell from −5.30 to −1.70 nm. Both central wavelengths were stable over 80%, 90% and 100% observation windows. Their difference still exceeds 0.30 nm, and the peak powers differ by 6.175 percentage points against 2. Even the closer r24 peak misses the filed position by +0.307923 nm. At the filed wavelength the reference power is 0.71532. The short-wavelength r24 peak at 1524.0 nm fails its own window test. No registration qualifies.

| Port | Power differences within 0.02 / eligible | Phase differences within 0.10 rad / eligible |
| --- | ---: | ---: |
| Reflection | 958 / 1003 | 0 / 4 |
| Through | 722 / 986 | 2 / 982 |
| Drop | 753 / 995 | 0 / 953 |
| Add side | 958 / 1003 | 2 / 6 |

The remaining bins were excluded by the original masks. Very few weak-return phases qualify. The raw comparisons above include no fitted delay or peak shift.

On the finer mesh the independently predicted straight and bend displacements miss by at most 0.06911 and 0.05079 nm respectively. On the coarser mesh both fail, with worst errors of 0.64728 and 0.62486 nm. The even first harmonic and stationary predictions both fail on each mesh. The [additional angular average](verification/ring-angular01.json.gz) accounts for more orientations of the guide. All 32 cubic predictions and 288 fine-window comparisons per mesh meet the displacement tolerance. Simpler two-direction and quadratic rules pass here too. This success concerns motion within one mesh. It does not explain the remaining difference between meshes.

The independent r28 repeat ran 156,753 device steps and recorded 2,703.785 s of CUDA events. The [interrupted prefix check](verification/ring-quarter01-prefix.json.gz) matched all 23 arrays in each straight reference and all four arrays in each of the first three observation windows. The terminated worker lacks a final receipt. Its cold restore failed allocation. Only the complete acquisition from zero enters the physical comparison.

The original local fields and frozen numerical environments are required for full replay. With CUDA hidden, use a fresh output path for each command.

```sh
python -m scripts.review_quarter01 datasets quarter.gz
python -m scripts.review_angular01 datasets datasets/ring-angular01 quarter.gz angular.gz
python -m scripts.review_quarter_recovery datasets prefix.gz --prefix datasets/jan01-qa/quarter/signal-15-resume.json
```

### Restarting the loaded ring in another process

A previous attempt to restore the saved state exhausted the GPU allocator on the first update. At that point the original stage still held the template arrays as well as the restored arrays. The [separate diagnostic](verification/ring-quarter01-cold.md) releases the obsolete reference when loading the new state. The allocator fraction remained 0.375 and the Maxwell update was unchanged. The new worker remeasured both memory controls and required 11,618.47 MiB free.

One process stopped after 55,296 updates. A fresh process resumed at sample 6,144 and finished step 156,753. The [comparison with the uninterrupted run](verification/ring-quarter01-cold.json.gz) matched the dtype, shape and bytes of all 106 arrays. These cover the two straight references (46 arrays), the loaded result (24), eight observation windows (32) and the last saved state at step 147,456 (4). The loaded projection includes all 17,417 samples. This verifies that specific controlled restart. Accidental termination during a write and other devices remain untested.

Run `python -m scripts.review_quarter_recovery datasets cold.gz --cold` on the local records to verify the comparison. For a fresh test use the [registered procedure](verification/ring-quarter01-cold.md) with a separate empty diagnostic directory. The CUDA-event total of 2,778.136 s includes windows before and after restart. The 1,919.503 s wall interval covers the final worker alone. Neither is a speed benchmark.

### Does the same angular average describe changes between meshes?

Subtracting two vertical placements on the same mesh eliminates any bias common to both. To expose that bias we [compared absolute rail indices](verification/ring-between01.md) at 1548.3870967741937 nm between the two meshes, using the same tangent models. The [record](verification/ring-between01.json.gz) keeps each of four half-cell wavelength/group-index scales, two crops and all lateral combinations. The cubic rule counts 512 combinations per registration. The nine fine-window pairs give 4,608 comparisons. These are sensitivity tests on the same six simulations.

| Vertical offset in cells | Measured r28 − r24 (nm) | Cubic prediction (nm) | Within 0.30 nm of registered shift | Within 0.30 nm of fine extrema |
| --- | ---: | ---: | ---: | ---: |
| 0 | +8.90 | +8.305 to +9.009 | 278/512 | 2,644/4,608 |
| ¼ | −1.70 | −2.302 to −1.628 | 256/512 | 2,304/4,608 |
| ½ | −5.30 | −5.970 to −5.198 | 256/512 | 2,376/4,608 |

The axial, linear and quadratic rules miss all three registered shifts for every combination. Even the largest crop effect is only 3.26 × 10⁻⁸ in the index difference. A freely chosen convex mixture of the four directions could fit all seven centre comparisons through all observation windows to a worst error of 0.24765 nm. That fit uses the same fields as the test.

A circular path gives equal length per unit angle. We then [required the integration weights](verification/ring-moments01.md) to reproduce the mean and mean square of cos(4θ) on this path. The smallest possible worst error across all windows is 0.29424 nm within meshes but 0.47038 nm between them. The second moment alone forces ≥0.46670 nm between meshes. The bounds use explicit nonnegative witnesses evaluated with rational arithmetic on the numerical coefficients. No such four-direction rule passes all lateral placements. Additional tangents, the actual distribution of offsets, dispersion and coupling remain unresolved.

Use `python -m scripts.ring_between01 datasets output.gz` with the original fields, single-threaded SciPy and a fresh output path.

### Does the isolated bend predict motion on each mesh?

Removing both buses leaves a terminated half-turn and straight leads. On each mesh we measured the change of its signed transmission phase relative to the half-cell vertical origin. The [protocol](verification/arc01.md) subtracts the corresponding change on a straight guide and accounts for the one extra cell in the lead. The comparison with the loaded ring uses both adjacent group indices measured on that mesh, so this checks a change of path phase with the couplers removed. It cannot establish a resonance wavelength independently of loaded-ring data.

| Cells/µm | Vertical change in cells | Loaded displacement (nm) | Bend estimate over eligible windows (nm) | Within 0.30 nm / all |
| ---: | --- | ---: | ---: | ---: |
| 24 | ½ → 0 | −5.60 | −5.626 to −5.524 | 36/36 |
| 24 | ½ → ¼ | −1.30 | −1.340 to −1.311 | 36/36 |
| 28 | ½ → 0 | +8.60 | +8.663 to +8.761 | 32/36 |
| 28 | ½ → ¼ | +2.30 | +2.337 to +2.381 | 32/36 |

The [complex amplitudes and all decisions](verification/arc01-score.json.gz) retain nine time gates per direction. For the 28-cell half-offset parent with half-width 15 and shift +1 µm/c the two power ratios are 1.023003 and 1.023002 against a ceiling of 1.02. This invalidates eight comparisons, counting two translations, both directions and two group scales. Of the 136 remaining comparisons the largest error is 0.16084 nm rounded upwards. All 16 full-record sensitivities are within 0.105 nm. The tests share references and windows.

The tighter index test exposes a different limitation. For the zero placement on the coarser mesh, the cubic angular model passes 172/288 predictions to 0.0005 in index even though all 288 phases agree within 0.10 rad. This failure is visible before introducing either bus. The mismatch between meshes remains open.

On the original records use `python -m scripts.review_arc01 docs/verification/ring-quarter01.json.gz result.gz`. The 12 new runs used one NVIDIA device in sequence. Nineteen sensor requests timed out. The 164 valid samples reached 7,406 MiB and 86.9 °C, with gaps up to 108.11 s. True peaks are unknown. To verify the displacements from archived outgoing and incoming amplitudes alone, run `python -m unittest discover -s tests -p test_arc01_score.py`.

### Does the bend follow the change between meshes?

Taking a phase difference on one grid removes any common error on that grid. We therefore repeated the comparison from 24 to 28 cells/µm at fixed vertical placement. The reference port separation changes from 7.750 to 7.714286 µm. Using the simulated axial index on each mesh, the straight phase change matches the prediction from both lengths to within 0.000064 in equivalent index. The [bend comparison](verification/bend-transfer01.md) removes the straight phase change and the calculated contribution of one extra pitch of lead on each mesh.

| Vertical placement in cells | Loaded shift (nm) | Eligible bend estimates (nm) | Within 0.30 nm / all |
| --- | ---: | ---: | ---: |
| 0 | +8.90 | +8.763 to +8.988 | 144/144 |
| ¼ | −1.70 | −1.737 to −1.660 | 144/144 |
| ½ | −5.30 | −5.472 to −5.310 | 128/144 |

The [signed record](verification/bend-transfer01.json.gz) includes both directions, nine gates, two crops and four scales from the original loaded spectra. The half-cell power failure disqualifies 16 comparisons. The largest eligible error is 0.17203 nm against registered centres. Comparing with each of the nine fine-window differences, 3,744/3,888 pass with maximum eligible error below 0.11583 nm. All 48 separate full-record comparisons with registered centres pass.

The change is already present with the two buses absent. This implicates propagation on the bend or its terminations. It does not distinguish those two effects. For the cubic straight-rail average, only 3,164/6,656 eligible comparisons to the inferred bend index change agree to 0.0005, although all 6,656 agree to 0.10 rad. The loaded mesh changes themselves still exceed 0.30 nm in every row. No peak has been moved.

Use `python -m scripts.bend_transfer01 output.gz` with the original fields and single-threaded SciPy. In the archived result subtract `observed_nm` or any of the nine `windows_nm` entries from `predicted_nm` to recover each signed residual. To verify the predictions from the input and output port amplitudes use `python -m unittest discover -s tests -p test_bend_transfer01.py`.

### Predict three peaks without the loaded group index

Could the successful shift estimate depend on taking the group index from the loaded ring? We computed the complex bend transmission divided by straight transmission across 1490–1610 nm. After accounting for the extra pitch of lead, we identified wavelengths where two identical half-turns would produce an integer number of cycles. The [procedure](verification/free-bend01.md) uses neither the loaded peak positions to set the phases nor the loaded group indices. The target spectra had already been seen.

The [three roots per case](verification/free-bend01.json.gz) reproduce the changes in the central peak. The 240 eligible comparisons all pass 0.30 nm across four within-mesh and three between-mesh differences. All 2,160 eligible comparisons against finer spectral windows pass too. Of 432 adjacent spacings, 316 are eligible and all pass to within 0.262 nm.

**Every eligible absolute position misses.** All 528 lie between 0.3559 and 0.6767 nm below the corresponding loaded peaks. The other 120 of 648 comparisons comprise 108 unqualified short-wave targets on the coarser grid and 12 exclusions at the finer half-cell placement. The separate full-record calculation misses 60/60 eligible absolute positions while passing all 36 eligible spacings. Many checks share the same pulses. The offset is consistent in sign across both grids. It could include coupling to the buses and the difference between a terminated turn and a closed ring. It cannot be used to move a reported peak.

Run `python -m scripts.free_bend01 NEW_DIRECTORY NEW_RESULT.gz` with the original fields. In each flag, bits 1, 2, 4 and 8 indicate isolation, straight power, bend power and reciprocity. Require all four at the anchor and root for time gates. The full record has no isolation window. Counts give passing, eligible and total numbers in that order, first for the nine gates and then for the full record. `python -m unittest discover -s tests -p test_free_bend01.py` independently checks every comparison from the archived roots.

### Does the first loaded round trip locate the resonance?

Two [successive pulse ratios](verification/turn01.md) in each loaded device recover the peak positions. Across 15 qualified peaks and nine overlapping windows, the largest absolute errors from either ratio are 0.096 nm at the drop, 0.146 nm at the east probe and 0.272 nm at the top. All 135 comparisons at each probe between the two ratios also pass 0.30 nm. The three disqualified short-wave targets on r24 remain excluded. These estimates use the same devices as their targets. They locate the phase difference relative to the isolated-turn prediction in the first loaded passages. They cannot establish its cause or spatial convergence.

The [signed amplitudes](verification/turn01.json.gz) tell a different story. The first two drop pulses A and B predict the third to within 0.001031 of the straight incident amplitude at all qualified peak wavelengths. Yet summing a train with the same ratio B/A indefinitely passes just 20/135 power and 128/135 phase comparisons. The worst eligible power error is +41.67 percentage points. Test [finite trains](verification/tail01.md) before attributing the difference to changed attenuation.

Run `python -m scripts.turn01 datasets NEW.gz` then `python -m unittest discover -s tests -p test_turn01.py`. Keys give mesh and vertical translation in quarters of a cell. For each channel and time gate the scan holds minimum and maximum phase increments, crossing count and the three adjacent roots (nm, modulus, residual rad, isolation mask and validity). Bits 1, 2 and 4 report isolation of A, B and C. The drop packets and full response give real and imaginary parts at the native planes divided by the same straight incident wave. Each score gives qualified passes, qualified count and numerical passes including excluded cases, out of 162. Scores compare B/A, C/B and their difference, then third pulse, steady power and steady phase.

### Can a finite measurement explain the power error?

Stopping the tapered sum at 35 arrivals gives 18/135 eligible power passes and 130/135 phase passes. Every [contiguous partition](verification/tail01.json.gz) reconstructs the signed native drop to 10⁻¹⁰ complex. The final omitted fragment contributes at most 0.000240 of the incident amplitude on qualified targets. Using the first two individual, five-pulse or seven-pulse groups to predict the rest gives 15, 18 or 21 joint passes out of 45. Failures in the held groups alone number 9, 24 and 21. The common phase test passes all 45 in each set. Finite duration and incomplete gating therefore leave a power discrepancy. Test [a second damped contribution](verification/pair-turn01.md).

Run `python -m scripts.tail01 datasets NEW.gz`. Each shift and wavelength lists a prompt sample, 35 integrated packets and one remainder as signed real and imaginary pairs. Scores give total tests, qualified targets, then passes for the group conditions, power, phase and all together among those qualified. `test_tail01.py` checks the sums independently.

### Predict the late pulses from the early field

A [second-order recurrence](verification/pair-turn01.md) predicts each complex block from the preceding two. Fit using only the first 8, 12 or 16 blocks at the known peak wavelengths. Extrapolate to 35 without any later inputs. The [results](verification/pair-turn01.json.gz) separate stability, complex error on unseen blocks, and total power and phase.

| Observed blocks | One previous block, joint passes | Two previous blocks, joint passes | Two previous blocks, largest absolute power error |
|---:|---:|---:|---:|
| 8 | 18/45 | 36/45 | 0.03732 |
| 12 | 21/45 | 45/45 | 0.01078 |
| 16 | 33/45 | 45/45 | 0.00704 |

Each denominator represents 15 qualified peaks at three correlated gate positions. Nine excluded cases per fit remain in the data. At eight blocks the second-order fit has three unstable predictions. At twelve, the worst unseen block error is 0.000657 of the incident amplitude and the largest phase error is 0.01326 rad. This supports using more of the early history at known peak wavelengths. It does not identify two physical modes. Test [the full band](verification/band-turn01.md) next.

Run `python -m scripts.pair_turn01 NEW.gz` from the repository root. Within each case, wavelength precedes gate shift. Each row lists eligibility, fit conditions, maximum held error, signed power and phase differences and the four pass flags. The fit conditions store the singular value ratio, minimum and maximum root moduli, independently verified error or null, and validity. `test_pair_turn01.py` independently solves the equivalent real system for every case.

### Recovering the spectrum from a shortened time series

**The first passing second-order fit uses 20 complete blocks.** For the central partition this is a cutoff at 1861.5 µm/c of a requested 3200 µm/c. The first-order fit needs 28 among the tested lengths. All native simulations ran for their full duration. The truncated inputs contain only the earlier drop fields and the matched incident spectrum. No peak positions were supplied during prediction.

The [original](verification/band-turn01.md) and [extended](verification/extent-turn01.md) studies each cover 1,003 samples per spectrum, six loaded geometries and three correlated choices of boundary. The table counts failed wavelength tests among 17,952 eligible for power. Of these 17,244 are also eligible for phase. Separate peak comparisons use 45 eligible maxima out of 54. A power pass at a fixed wavelength can coexist with a phase failure when comparing two distinct maxima.

| Blocks | One previous block, failed samples | Two previous blocks, failed samples | Two previous blocks, failed peak phase | Largest root modulus for two |
|---:|---:|---:|---:|---:|
| 12 | 533 | 847 | 4 | 1.09453 |
| 16 | 294 | 300 | 0 | 1.01687 |
| 20 | 69 | 0 | 0 | 0.99642 |
| 24 | 3 | 0 | 0 | 0.98550 |
| 28 | 0 | 0 | 0 | 0.98168 |

All 300 failures at 16 blocks are unstable roots on r24 at zero or quarter-cell placement. None was clipped. At 20 blocks the largest absolute pointwise power error is 0.005118, the largest phase error 0.01556 rad and the largest error in the unseen field or remainder is 0.001472 of the incident amplitude. At independently selected maxima the largest displacement is 0.10 nm, power error 0.003568 and phase error 0.09538 rad. No mesh, vendor or stopping-rule qualification follows. The comparisons use an existing set of six simulated devices.

Run the following commands again with `--long` appended to each and fresh directories. The two forecast runs take only the shortened inputs. The replay of the full response checks the signed partition and the three original peak targets.

```sh
python -m scripts.band_turn01 extract datasets PREFIX
python -m scripts.band_turn01 forecast PREFIX FIRST
python -m scripts.band_turn01 forecast PREFIX SECOND
diff -qr FIRST SECOND
python -m scripts.band_turn01 score datasets REPORT.gz --forecasts FIRST
```

[12/16 results](verification/band-turn01.json.gz) and [20/24/28 results](verification/extent-turn01.json.gz) include forecast file digests. Each case lists shifts −1, 0, +1. The three count rows give eligible bins, eligible misses and misses before exclusions in order of fit, held field, power and phase. Joint counts use the union of eligible misses. Extrema give wavelength index and value for eligible power, phase and field, ineligible power and phase, then the largest modulus. Peak data give observed and predicted indices, signed wavelength, power and phase errors, phase eligibility, predicted amplitude check and original peak qualification.

### Does a second acquisition confirm the extrapolation?

The r24 half-cell ring has [a separate run twice as long](verification/late-turn01.md). A fit to 20, 24 or 28 blocks of the short record predicts 71 blocks of the longer one. At each prefix the second-order model passes all 3,009 signed spectral checks, including the three placements of the time boundary. Its largest complex error across the six earlier tail wavelengths is 0.002996. The first-order model still misses nine powers with 28 blocks. These are separate deterministic runs on the same discretisation. Despite different acquisition IDs, each straight archive matches its counterpart byte for byte. The first 16,795 time samples, 671,800 loaded projection values and 50,385 H<sub>z</sub> probe values also match exactly. Only the additional 16,796 samples test extrapolation beyond the shorter run. The earlier peak measurements were known.

**Eight central peak phases fail.** In [all eight cases](verification/late-turn01.json.gz), selecting the two maxima separately on the 0.1 nm grid shifted the comparison by +0.1 nm. At the predicted wavelength the signed phase error is at most 0.00290 rad, while the observed phase changes by −0.13171 rad over that single step. Their sum reproduces the original failures. Recomputing both transforms on [denser grids](verification/peak-turn01.md) passes both peak tests for every one of those cases. With 0.0025 nm sampling the [second-order errors](verification/peak-turn01.json.gz) across all three peaks are at most 0.0225 nm, 0.005452 in power and 0.02677 rad. The grid accounts for these eight phase misses. The original three short-run exclusions and the inter-mesh shift remain.

Use `python -m scripts.late_turn01 datasets TRACES`, repeat with `--score LONG.gz`, then run `python -m scripts.peak_turn01 datasets TRACES DENSE.gz`. Each order and prefix lists three shifts, each with blue, centre and red results. Dense rows give fixed-frequency and observed phase contributions, both refined maxima (indices, nm, power and rad errors), joint pass and sampling diagnosis, null if no original phase miss. `test_late_turn01.py` checks the decomposition independently.

## Does lateral averaging predict the shift between meshes?

A straight guide stays at one lateral offset while a bend crosses the grid. We therefore averaged the straight-guide index over [eight lateral translations](verification/ring-slide01.md) on each of four directions. The 316 cases comprise 300 new roots, eight recovered controls and eight electric-field checks. We kept the 80%, 90% and full-duration peak windows separate.

The cubic angular rule with all eight translations passes **144/144** comparisons of the shifts within a mesh but only **18/216** between meshes. For the half-cell stack the predicted change is −5.043 to −4.968 nm against −5.374 nm at full duration. The quarter-cell range is −1.353 to −1.333 nm against −1.679 nm. Even a free nonnegative mixture of directions has a worst error of at least 0.37874 nm over the joint window tests, above the 0.30 nm limit. These bounds apply to this quadrature.

The quadrature itself fails. Comparing even and odd offsets misses 12/56 index changes, all on the axis and diagonal between meshes. The largest disagreement is 0.001064 against 0.0005, whereas changing the crop alters a difference by at most 5.47 × 10⁻⁸. The [index arrays and exact witnesses](verification/ring-slide01.json.gz) retain every case. To check the two failed directions separately, [interleave eight more origins](verification/slide16.md). Replay the original reduction with `python -m scripts.review_slide01 datasets datasets/ring-slide01 NEW.gz` in the CPU ring environment.
