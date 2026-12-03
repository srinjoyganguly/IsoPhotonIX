# Ring spectra and grating radiation

The ring studies launch a guided mode and measure transmission, reflection and the two upper-bus outputs. The grating studies measure radiation from a guided input and, in a separate experiment, coupling from an incident Gaussian beam. The tables identify the physical dimension, mesh, solver and execution target for each measurement.

## Reproducing the eight-period grating comparison

The local silicon grating extends uniformly in its transverse direction. It has eight 620 nm periods, a 260 nm ridge, a 160 nm etch and a 100 nm residual film. A guided input illuminates the eight teeth. Upward radiation, downward radiation and the two guided outputs are separate measured fractions of injected power. Fiber coupling for the finite-width device requires its fiber field and physical aperture. [Source design](https://www.flexcompute.com/tidy3d/examples/notebooks/GratingCoupler/) · [Geometry and acceptance criteria](verification/grating-xz-sampling-protocol.json)

| Measurement at 1550 nm | Guided through | Guided return | Upward | Downward |
| --- | ---: | ---: | ---: | ---: |
| FDTDX, 40 cells/µm, NVIDIA | 0.15824 | 0.08629 | 0.53932 | 0.17459 |
| Meep, 40 cells/µm, CPU | 0.15705 | 0.08725 | 0.54240 | 0.17332 |
| Meep, 60 cells/µm, CPU | 0.15858 | 0.08581 | 0.53843 | 0.17548 |

FDTDX used 354.35 seconds of elapsed CUDA events across 14 native field integrations. Six independent Meep calculations used 267.78 seconds of worker wall time on one CPU thread. For the full five-wavelength comparison with Meep at 60 cells/µm, the largest difference in any of the four directional powers was 0.00308. The largest through and return phase differences at the physical ports were 0.0684 and 0.0912 rad. At equal 25 nm spacing, the 1550 nm return phase differed by 0.1082 rad and exceeded the 0.10 rad acceptance limit. [GPU spectra, timing and masks](verification/grating-xz-sampling.json) · [Independent Meep measurements](verification/grating-xz-meep.json)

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

An independently computed discrete Yee propagation constant reproduces both archived straight-guide GPU runs. At 1548.387 nm the r24 continuous-axis eigenmode has index 1.90582427. Including both temporal and axial discretization gives 1.91238955, compared with 1.91238936 measured from the native two-plane phase. Maximum errors across five wavelengths, three time windows and two transverse apertures were 1.34 × 10⁻⁶ at r20 and 5.75 × 10⁻⁷ at r24. The same frozen-material calculation on the Ansys port grid predicts 1.93978 to 1.94173 at two timestep endpoints. The difference in the axial/time correction between the filed grid and r24 is only 0.00069 to 0.00265 in effective index. The complete straight-guide phase difference would overpredict the 4.892 nm ring shift. The actual vendor timestep and the loaded cavity phase remain unverified. [Discrete equations, native phases and numerical controls](verification/ring-yee-phase.json)

## Complementary bends and ring phase

The GPU experiment sends a guided mode through 90° and 270° bends having the same radius, wall profile and two terminal transitions. The ratio of the two measured complex transmissions gives the incremental phase over a nominal half-circle. Independent straight guides determine the phase acquired in their leads. Repeating the calculation on two meshes tests how much of a modeled ring resonance can move as the discretization changes. Both commercial examples specify the geometry. The isolated complex bend transmissions in this comparison come from the local FDTDX runs. [Native fields, masks and uncertainty definitions](verification/differential-bend.json) · [Geometry and terminal checks](verification/differential-bend-geometry.json)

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

All six frequency-domain linewidth estimates passed their sampling and duration tests. The post-source field measurements failed the independent free-decay and held-out single-pole criteria in all six cases. The reported Q values describe the measured spectral widths. The data leave the intrinsic and external decay rates unresolved. [Independent multi-probe pole fits](verification/loaded-ring-poles.json) · [Held-out decay-window results](verification/loaded-ring-holdout.json)

A separate calculation tested whether the angular pattern of the sampled ring walls explains the opposing-port trend. A straight-guide phase measurement near 1545.675 nm gave an approximate azimuthal order of 24. The test therefore measured angular order 48, with neighboring orders as controls, on the same six native tensors. Shifting by half a cell increased the measured sum of reflected and upper-add power by a factor of 1.42 at 20 cells/µm and reduced it to 0.383 at 24 cells/µm. The core-area harmonic decreased on both meshes, while a radial test field projected through the full reciprocal material operator increased on both. Both radial weights gave the same disagreement. The numerical quadrature, integer translation and square-symmetry checks all passed. The registered geometry-only explanation failed. A physical boundary-shift calculation requires both eigenfields at the silicon interface, including their continuous tangential electric and normal displacement components, plus a specified boundary displacement. Equations 11–12 of Johnson et al. give the corresponding first-order coupling integral. The local numerical wall operator also needs propagation checks. [Boundary perturbation theory](https://doi.org/10.1103/PhysRevE.65.066611) · [Registered angular test](verification/ring-wall-angular-protocol.json) · [Angular harmonics and numerical limits](verification/ring-wall-angular.json) · [Measured ordering and squared proxies](verification/ring-wall-angular-figure.json)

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

At the local drop peak, 1545.675 nm, the opposite circulating share was **4.56% at the east wall and 5.46% at the west wall**. Here the denominator is the sum of the two fitted traveling-state powers. Independent electric-only fits gave 4.69% and 5.60%, and magnetic-only fits gave 4.62% and 5.53%. Direct signed y flux divided by incident guided power was +4.680 and −3.851. Local circulating power can exceed injected power through resonant buildup. Across the nine registered wavelengths, both walls cleared the magnitude and control thresholds at 1545.675 and 1546.5 nm. Only the west wall cleared them at 1545.0 nm. At the filed Ansys peak, neither wall cleared them. The new observation preserved the external time traces exactly and reproduced all four external powers. This resolves two-direction propagation near the shifted local resonance. The measurements leave its scattering location open. [Frequency-resolved signed fields, nulls, masks and timings](verification/loaded-ring-direction.json) · [Independent electric and magnetic fits](verification/ring-circulation-longitudinal.json) · [Reviewed signed flux maps](verification/loaded-ring-direction-figure.json)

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

Five further full-height NVIDIA runs at 20 cells/µm measured the upper semicircle with its 100 nm bus gap and with the upper bus removed. Lower-left and lower-right launches separately illuminated each geometry. Two additional launches included a lower-arc notch to test predictions against a different incoming field. The original two-bus lower-left run supplied the sixth dataset. East and west y = 0 planes use the same signed curved-guide reference states throughout. Both incoming directions point along +y. All nine dielectric tensor rows and four reciprocal links were compared on both mirrored source apertures and their halos, covering 563,160 values. The five new stages took **4,329.61 CUDA-event seconds** and **4,481.87 native worker seconds**. The experiment used the Ansys geometry. The available Tidy3D comparison in the preceding section uses the open semicircle and external leg. [Predeclared experiment](verification/ring-upper-response-protocol.json) · [Mirrored source checks](verification/ring-upper-source-halos.json) · [Native matrices, signed phases, gates and timings](verification/ring-upper-response.json)

**None of the nine wavelengths qualified for attribution of the closed-ring return.** In the two-bus case the projected held-out return agreed within 0.0243 per unit incident tangent amplitude. The east cut still missed **25.9–41.6%** of the measured combined tangential E/H field. Removing the upper bus gave a similar **26.4–42.5%** error. Every unnotched drive stayed below 4.83% over both cuts, all wavelengths, both apertures and all three time windows. The bus-absent estimates also failed four power-variation checks, three complex-variation checks, two held-out prediction checks and one signed passivity check. At the local drop peak of 1545.675 nm the projected magnitude of the bus-induced change in the east return was **0.00279**, against a **0.0580** detection threshold. Decomposing the actual two-bus lower-left drive gave component magnitudes 0.0171 from same-side return and 0.1964 from propagation from the opposite cut. All 108 drive/side/wavelength interpretations retain their unqualified status. [Coherent return paths and fixed-input counterfactual](verification/ring-loaded-return-paths.json) · [Projected response figure](verification/ring-upper-response-figure.json)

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
