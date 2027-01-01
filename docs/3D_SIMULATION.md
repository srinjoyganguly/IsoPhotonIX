# Run and inspect a finite-height 3D waveguide

This guide covers the rectangular waveguide study. The library taper has its
own schema, access guides and validation. [Finite-height taper fields](TAPER_FIELDS.md).


The 3D editor runs supported straight guides with Meep or FDTDX on CPU or NVIDIA.
The [Meep CUDA worker](PACKAGING.md#optional-meep-cuda-worker) requires the default Ey
sheet, whole-cell dimensions and no point or modal probes. It evolves Maxwell fields in all
three spatial dimensions and saves Ex, Ey, Ez and the actual material volume.
The standard sheet study uses absorbing boundaries on all six faces. The earlier 2D
slab workflow remains separate.

## Complete the local journey

1. Start the application using [SETUP.md](SETUP.md) and open **3D design**.
2. In the **Finite-height waveguide study** panel, choose **Open runnable 3D
   waveguide**. This replaces the draft with the supported example; Undo retains
   the editor's earlier design.
3. Select the core in the scene and edit its width or finite height. Numeric
   edits commit on Enter or blur. After changing height or the domain, choose
   **Fit substrate to core** and review validation. Domain X and core length
   must agree.
4. Review wavelength, background index, resolution, duration and PML thickness.
   The study displays a bounded grid estimate and a planning memory allowance;
   this allowance is not a measured peak-memory guarantee.
5. Select an available **Meep CPU**, **Meep NVIDIA GPU**, **FDTDX CPU** or
   **FDTDX NVIDIA GPU** target, then **Run 3D simulation**. GPU initialization or execution
   failure never starts a CPU retry. Only one simulation runs at a time; an
   active run can be cancelled.
6. Inspect the computed final snapshot using **Plane**, **Component**, and
   **Slice position**. XY cuts vary z, XZ cuts vary y, and YZ cuts vary x.
   Each slice reports the actual saved coordinate and simulated time. The
   field color scale is fixed across slices of the selected component.
   **Material grid** shows the corresponding relative permittivity samples.
7. Use **Export 3D results .zip** for numerical arrays, the exact study,
   execution metadata, logs, checksums and an offline run passport. **Save run
   configuration** retains the immutable settings of that run. Later geometry
   edits do not relabel earlier results. **Recent 3D runs** reopens saved jobs.
8. To compare repeated runs, open **Same-study comparison**, select a saved
   reference from the same solver, then **Compare saved runs**. The service
   rejects incompatible studies; export accepted metrics with **Export
   comparison JSON**. This checks repeatability, not commercial accuracy.

The 3D viewport remains a geometry view. Field slices below it come from the
saved solver volume; the application does not paint an invented field onto the
preview. This increment records final-time 3D fields, not a 3D time animation.

## Read weak fields and measure along a ruler

In a saved 3D study, start with **Field contrast → Linear**. If strong peaks obscure weaker structure, try **Asinh 10×** or **Asinh 100×**. Blue and orange still denote negative and positive field. The legend marks the actual field values at quarter intervals along the colour bar. For a signed value divided by the full component peak, \(q\), the colour coordinate is \(\operatorname{asinh}(s q)/\operatorname{asinh}(s)\). The setting \(s\) controls curvature. It does not multiply field values. Linked sections share this setting. Probe readings, plots and exports retain the original units. The material map always uses a linear scale.

Click on the map to pin the first sample. Choose **Set ruler start**, then click a second sample or use the arrow keys. **Along ruler** plots the signed field against distance from the first sample in µm. Toggle **Material grid** to inspect the same path in relative permittivity. The two endpoints are saved samples. Between them the viewer uses bilinear interpolation in physical coordinates at every grid crossing and interval midpoint. On a nonuniform grid, a straight physical line can bend on the sample map. The plotted minimum and maximum apply to the listed points. Intermediate permittivities across a boundary can mix two materials.

**Export profile CSV** includes distance, x, y and z in µm and both interpolated quantities, with `bilinear` in the column names. The spacing can vary along the ruler. Choose either axis button for the original row or column of stored samples. **Clear ruler** removes the start point. Selecting a different section or component clears the ruler.

## Inspect three sections through the same point

In **Studies & results**, open a completed 3D field study. Pin a point on the field map and select **Linked sections**. The XY, XZ and YZ views share the sample under the crosshairs. Use **Component** for Ex, Ey or Ez. All three use the same signed scale for that component across the full volume. **Material grid** uses the permittivity range on the three visible sections. The small drawing shows the planes between the first and last recorded coordinates along each axis.

Click any map or focus it and use the arrow keys. Right and up follow increasing coordinates. Hold Shift for ten cells. To locate a physical point, enter X, Y and Z in µm and choose **Go to sample**. Studio selects the nearest stored coordinate on each axis and displays the result. Halfway values select the smaller coordinate, allowing for floating-point rounding. **Centre** applies the same rule to the midpoint of each recorded axis. This may differ from the slice you opened. Entries are shortened only when they still select the same sample. Hover over an entry or export the profiles for the stored precision. Points outside the saved coordinate ranges are rejected.

Choose **Pin reference A** and move the white crosshair B. The table shows both stored samples, their straight-line distance in µm, and B minus A for position, signed field and relative permittivity. The orange ring appears on each section that contains A. The 3D locator shows both points even when they lie in different planes. **Swap A and B** reverses the differences. **Export points JSON** saves the run, component, sample indices, coordinates, snapshot time when available, values and differences at full precision. Leaving the linked view or changing the component clears A.

**Profile** opens the chosen section with the probe pinned. **Export three profiles CSV** writes one line through the shared point along each of X, Y and Z in turn. The first column identifies the line. Each row includes the saved position in µm, the selected signed field in source units and the corresponding relative permittivity. The shared point occurs three times. The viewer checks both recorded quantities along each entire intersection before drawing or exporting. A field profile is an instantaneous sample. It cannot determine transmitted power or modal amplitude on its own.

## Compare the guide on two meshes

Run the same Meep 3D waveguide at two resolutions on the same target using the default Ey sheet. Leave the domain, materials, wavelength, end time and PML unchanged. For a 40 to 52 cells/µm comparison on the original NVIDIA guide, use both fine mesh buttons. The 40 preset asks for 60 fs and reaches the same 60.041537 fs as the 1,872-step preset at 52. Typing 60 fs at 52 would stop one step early and is rejected. In either completed run, open **Compare meshes · Ey profiles** and select **Second mesh**. Studio checks the solver version, archived numerical implementation, source, coordinate axes and actual end times. Rounding to whole time steps can give different physical end times at the same requested duration. Studio rejects pairs more than 0.000001 fs apart.

Select **Centreline** for the x direction or a station at x = 1, 1.5 or 2 µm for a transverse profile. Each station samples y from −1 to +1 µm in 20 nm steps at z = 0. These options appear only when both grids contain the full line outside their absorbing layers. The four small graphs share one vertical scale for the signed difference. Their L2 values use the respective finer trace. If the guide has an unrotated box with ID `core`, the transverse view shades the drawn core in blue wherever both edges fit inside the profile. Check **Material grid** separately for the permittivity actually sampled by the solver.

The upper graph overlays the two final signed fields. The lower graph subtracts coarse from fine. Move along the graph or use the slider and arrow keys. **Go to maximum** finds the largest absolute difference. Studio interpolates linearly in three dimensions on the saved cell centres to sample y = z = 0 at 101 positions from x = 0 to 2.5 µm every 25 nm.

**Relative L2** divides the norm of the difference by the norm of the finer trace. **Mean-square change** divides the absolute change of mean squared Ey by the finer mean square. Both are undefined if the finer trace vanishes. Neither is a power or modal phase measurement. Even exact agreement here would leave the fields away from this line untested.

Choose **Measure interval** to see where two meshes disagree. Click two distinct sample positions, in either order. With the slider focused, use the arrow keys and press Enter to mark each endpoint. Escape clears the selection. **Go to interval maximum** finds the first largest absolute difference inside the marked range. Switching profiles clears the marks.

Both endpoints count. The interval readout gives the distance between them and the root mean square (RMS) of fine minus coarse Ey over those samples. The local L2 ratio uses only the finer field within the marks as its reference. The share of squared ΔEy divides the sum of squared differences inside the marks by that sum over the entire profile. A zero denominator displays as undefined. These are equally weighted samples, with no integration or adjustment for phase. **Export interval CSV** saves just those samples in increasing coordinate order, including the A and B labels, sample indices, both resolutions, position in µm, actual time in fs and signed fields.

**Export trace CSV** includes the selected profile on both meshes and their signed difference. **Export mesh report** includes every available profile and adds the settings, run IDs, step counts, solver identity and checksums of the array files. Use **Same-study comparison** separately to check repeats at a single resolution.

## Edit the source and inspect six field components

Open a finite-height project in Studio, choose **Studies & results**, then **Edit study**. Select a target and enable **Edit sheet source**. Set the X position in micrometres, Ey or Ez polarization and signed amplitude. FDTDX exposes the propagation direction of its E/H plane. The Meep electric-current sheet emits toward both ends of the guide. The initial settings use the original Ey excitation.

Select **Add field probe** for each physical coordinate, apply the settings and run. Each receiver displays signed time traces of Ex, Ey, Ez, Hx, Hy and Hz. The native solver also accumulates their complex phasors at the drive wavelength. Open **Local spectral energy flow** to inspect the real and imaginary parts of ½ E × H* along each axis. A negative real X component indicates energy flowing toward decreasing X at that point. Numerical values use the solver's source and frequency-transform normalizations. Port power requires integration over a receiver aperture and a matched incident reference.

**Export run Python + notebook** preserves the physical positions, native source and full traces. FDTDX averages adjacent H half-steps, collocates the six fields and interpolates to the requested physical point. Meep records the E/H clocks separately and also exports a synchronized trace. Both compare the native DFT with an independent sum of all measured samples. [Signed probe checks](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/75e5311a7d17f7f5155b2284a62541e693b06fbf/docs/verification/guide-sheet-point-receivers.json) · [Studio interaction and export](verification/guide-sheet-probe-studio.json).

![Signed electric-field slices for physically reversed FDTDX sources and the signed power-flow density at both receivers](verification/guide-sheet-launch.webp)

The figure shows two independent FDTDX CPU calculations on a 160 × 80 × 80 grid. A central Ez sheet drives opposite directions in the same finite-height dielectric guide. The Ez slices share a scale and recording time. The two point receivers lie at x = ±1 µm, y = 0.09 µm and z = −0.06 µm. At 14 cells/µm the complex-mirror residual was 6.35%, above the 5% criterion. At 20 cells/µm the residual fell to 4.38%. The negative half-amplitude experiment and both polarizations passed their independent signed-field tests. [Source controls](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/75e5311a7d17f7f5155b2284a62541e693b06fbf/docs/verification/guide-sheet-source-controls.json) · [Two-mesh result](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/75e5311a7d17f7f5155b2284a62541e693b06fbf/docs/verification/guide-sheet-source-mesh.json).

### Measure guided power at several X planes

For a straight finite-height FDTDX study, choose **Add modal receiver** to place up to four planes. FDTDX uses its installed local Tidy3D mode solver on the CPU to obtain the fundamental quasi-TE profile. The selected CPU or NVIDIA GPU evolves the 3D Maxwell fields. The study uses the actual local material section, records the six complex field components across each nonabsorbing YZ aperture, and projects them onto the same power-normalized forward and backward basis. The displayed X coordinate is the sampled grid plane. Exports include the requested and sampled positions, the transverse coordinates, basis fields, effective index, complex amplitudes and signed total flux. Meep's custom-source option can separately resolve several MPB bands.

The signed −X sheet, four modal planes and two six-component point probes were exercised through Studio on the RTX 3080 Ti Laptop GPU. The same finite model ran independently on CPU. The largest relative L2 difference among the final fields, point histories, complex fields, energy flux, complete planes and mode amplitudes was 2.12 × 10⁻⁶. On each target the exported Python and notebook independently reproduced all 29 arrays and physical sampling times bit-for-bit. All four GPU acquisitions used 351,232 cells and 734 steps. Elapsed CUDA time was 0.729 s for Studio, 0.744 s for the observer-free control, 0.783 s for Python and 0.789 s for Jupyter. The receipt separates compilation and stepping for every acquisition. [Signed native comparison](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/bcc35cb6a63d9a0bb8b4dfb9ea53ed54418d5f26/docs/verification/guide-sheet-combined.json) · [Studio interaction and exports](verification/guide-sheet-guided-studio-gpu.json).

The first GPU run failed during local eigenmode postprocessing because its worker allowed only the CUDA backend. The corrected worker initializes the local CPU eigenmode callback and explicitly selects the verified GPU for Maxwell propagation. The failed run has no exported fields or retained CUDA-event time.

In the bundled guide at 1550 nm, receivers 0.5 µm apart measured propagation-phase errors within 0.0465 rad of an independent MPB calculation at 14 cells/µm and 0.0222 rad at 20 cells/µm. Forward and reversed launches gave downstream guided powers within 0.16% on matching planes. These checks use a finite uniform excitation. The dedicated two-port study supplies the matched incident acquisition used for complex S parameters. [Two-mesh validation](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/bcc35cb6a63d9a0bb8b4dfb9ea53ed54418d5f26/docs/verification/guide-sheet-modal-receivers.json) · [Independent propagation constants](verification/guide-sheet-independent-mode.json) · [Python and notebook replays](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/bcc35cb6a63d9a0bb8b4dfb9ea53ed54418d5f26/docs/verification/guide-sheet-combined.json).

## Supported physical model

The runnable example has a centred rectangular dielectric core on a substrate:

| Quantity | Default |
| --- | --- |
| Domain X × Y × Z | 8 × 4 × 4 µm |
| Core X × Y × Z | 8 × 0.75 × 0.5 µm |
| Core / substrate / background index | 2.0 / 1.44 / 1.0 |
| Substrate | Full domain X/Y; z from −2 to −0.25 µm |
| Free-space wavelength | 1.55 µm |
| Resolution | 16 cells/µm; Δ = 0.0625 µm |
| Computational grid | 128 × 64 × 64 cells |
| Requested duration | 60 fs; actual final time is solver-step dependent |
| Absorbing boundary | 0.75 µm PML on all six faces |
| Excitation | Ey-polarized finite sheet/plane at x = −2.75 µm |

All materials are real, isotropic, lossless and nondispersive. The core spans
both x PML regions so the straight guide continues to the domain faces. Its
finite transverse dimensions are essential: this is not the earlier thin
periodic extrusion. The source spans the core's y/z cross-section and ramps a
continuous sinusoid over four periods. Meep injects an electric-current sheet;
FDTDX injects a directed +x E/H plane. Neither is a solved waveguide eigenmode,
and their amplitudes are not cross-solver calibrated.

Only a centred, unrotated box with ID `core` and an optional flush box with ID
`substrate` are supported by this study. The substrate fills domain X/Y from
the bottom z face to the core bottom. Rings, couplers, cylinders, extra solids,
rotated cores, and arbitrary scene imports remain editable but cannot run as
this study. Visibility is presentation state: hiding a solid does not remove
its material from the simulation.

Validation enforces material-index ordering, at least four cells across each
core dimension, ten cells per wavelength in the highest-index material, eight
cells per PML, and clearance from transverse PML. The default limits are
1,200,000 cells and 1,200,000,000 updates. Only the plain Meep NVIDIA sheet
supports [larger grids](PACKAGING.md#larger-meep-cuda-guides) up to 4,194,304
cells with extra axis, memory and time-step checks. Two [higher-resolution
presets](PACKAGING.md#two-higher-resolutions-on-the-unchanged-starter)
allow 5,971,968 or 8,192,000 cells on the unchanged 60 fs starter.
The [4.5 µm width option](PACKAGING.md#extra-side-clearance-on-the-nvidia-guide)
allows 6,718,464 or 9,216,000 cells with the same fixed settings and extra memory checks.
On the original 4 µm width, the [52 cells/µm preset](PACKAGING.md#one-17997824-cell-snapshot-in-studio)
uses 17,997,824 cells and exactly 1,872 steps. Keep the preset duration.
Typing 60 fs would stop one step early and is refused at this resolution.
Allow at least 22,290 MiB free RAM, 11,520 MiB free GPU memory and 4,096 MiB
free disk. The five-minute worker timeout applies to every size. Check convergence separately.

## Sampling and discretization

Meep uses subpixel material averaging. Its `get_array` output interpolates
staggered field components to cell centres; `Dielectric` reports an effective
scalar permittivity at interfaces. The canonical export is 64 × 64 × 128 in
`[z,y,x]` order.

FDTDX rounds boxes and PML to its voxel grid. The adapter records requested and
actual box bounds and checks the initialized material array against that
translation before running. One shared integer interface keeps substrate and
core touching after rounding. FDTDX's raw fields occupy staggered Yee locations:
Ex is offset `(0.5,0,0)`, Ey `(0,0.5,0)` and Ez `(0,0,0.5)` cells from each voxel
origin. To display all components on one coordinate grid, the adapter averages
four neighbouring samples onto cell centres. It omits the positive outermost
cell on x/y/z so no edge values are extrapolated. Consequently the canonical
display export is 63 × 63 × 127, while the simulated grid remains 128 × 64 × 64.
The full raw fields and material grid are also retained.

These are explicit spatial sampling operations on actual numerical output,
not temporal interpolation. The exported metadata describes them. Scalar
permittivity grids near interfaces and source conventions differ between
solvers, so matching colors or peak amplitudes is not an accuracy comparison.
The saved domain includes absorbing PML cells.

## Configuration and command line

An executable study is a version 2 JSON document with
`study_type: "waveguide-3d"`. It contains the exact versioned geometry plus
wavelength, background index, grid resolution, duration, PML, solver and device.
**Export study JSON** saves this document. **Export geometry** saves only a
geometry draft and cannot replace an executable study configuration. Version 1
slab configurations still use the original 2D adapter.

From the repository root, after exporting a study or retrieving the default
from the running local service:

```bash
curl -fsS http://127.0.0.1:8000/api/example3d -o waveguide-3d-study.json
.venv/bin/python scripts/run_simulation.py waveguide-3d-study.json --output runs/my-first-3d-run
```

The API example selects Meep CPU. To reproduce a GPU run, use the exported
study with its original `solver` and `device`. Set `MEEP_GPU_PYTHON` for
Meep CUDA, `MEEP_PYTHON` for Meep CPU or `FDTDX_PYTHON` for FDTDX.
Use a new output directory. Check the 3D guide line in `isophotonix doctor`
before using Meep CUDA and verify the native step count in the result.

## Local API and exported arrays

| Endpoint | Purpose |
| --- | --- |
| `GET /api/example3d` | Canonical version 2 study |
| `POST /api/validate3d` | Validate a study; return grid estimates and assumptions |
| `POST /api/jobs3d` | Submit that study with an explicit available target |
| `GET /api/jobs/{id}` | Status, immutable configuration and process log |
| `POST /api/jobs/{id}/cancel` | Stop the active worker; partial arrays are not completed results |
| `GET /api/jobs/{id}/volume` | Saved coordinate axes, components, peaks and metadata |
| `GET /api/jobs/{id}/slice?plane=xz&index=32&component=Ey` | Exact saved field/material slice with coordinates |
| `GET /api/jobs/{id}/passport` | Inspectable provenance and file checks |
| `GET /api/jobs/{id}/export` | ZIP with numerical arrays and reproduction material |
| `POST /api/guide-mesh` | Compare two Meep waveguide meshes using `reference_run_id` and `candidate_run_id` in either order |
| `POST /api/compare3d` | Compare compatible completed runs using `reference_run_id` and `candidate_run_id` |

Slice planes are `xy`, `xz` or `yz`; components are `Ex`, `Ey` or `Ez`. An
omitted index selects the nearest saved coordinate to zero. An invalid index or
component is rejected. The old `/field` endpoint intentionally rejects 3D runs
instead of flattening their data into a 2D result.

`arrays.npz` contains `fields[component,z,y,x]` in Ex/Ey/Ez order,
`field[z,y,x]` equal to the Ey component, `epsilon[z,y,x]`, and increasing
`x_um`, `y_um`, `z_um` coordinates. FDTDX additionally preserves
`raw_fields[component,z,y,x]`, `raw_epsilon[z,y,x]`, and `raw_x_um`, `raw_y_um`,
`raw_z_um` voxel-origin coordinates. Add the component offset multiplied by
`grid_spacing_um` from metadata to locate a raw Yee sample.

For example, after extracting a result ZIP:

```python
import numpy as np

with np.load("arrays.npz", allow_pickle=False) as result:
    ey = result["fields"][1]
    zi = np.argmin(abs(result["z_um"]))
    xy_field = ey[zi, :, :]
    xy_material = result["epsilon"][zi, :, :]
    print("Actual slice z (µm):", result["z_um"][zi])
```

## Compare saved runs

The comparison requires the same solver, physical geometry, materials,
wavelength, resolution, requested duration and PML settings. Recorded solver
and runtime versions, source, boundaries and sampling conventions must match.
Saved coordinate axes and permittivity arrays must be identical; actual final
times must agree within 10⁻⁶ fs. Only execution device and presentation settings
may differ. A FDTDX CPU/GPU pair can therefore qualify, while a Meep/FDTDX pair,
different grids, or an edited core cannot. Missing or incompatible evidence is
an error, not a comparison result.

Metrics use the saved common-centre Ex/Ey/Ez arrays over the entire exported
volume, including source and PML regions. Each component reports maximum
absolute difference and relative L2,
`norm(candidate - reference) / norm(reference)`; the combined value uses all
three components. A zero reference norm produces an undefined relative value
(`null` in JSON). The tool does no resampling, interpolation between runs,
phase fitting or amplitude normalization, and assigns no accuracy pass/fail
threshold. FDTDX raw Yee arrays remain in each run export but are not the arrays
used by this comparison panel.

A small difference demonstrates repeatability under these conditions; it can
still reproduce a shared modeling error. See [VALIDATION.md](VALIDATION.md) for
the measured sensitivity, current evidence and requirements for an independent
accuracy or commercial-solver comparison.

## Verification and limits

[Meep evidence](verification/meep-3d.json) records actual 3D CPU runs, geometry
and downstream-field checks, finite-height response, and grid/PML sensitivity
experiments. [FDTDX evidence](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/fdtdx-3d.json) records actual CPU and
RTX 3080 Ti Laptop GPU runs inside WSL, exact material-grid checks, raw-to-display
sampling checks, an edited-height response, and explicit failure when GPU
visibility is removed. CPU/GPU relative L2 differences were approximately
1.4 × 10⁻⁶ for raw E and 1.2 × 10⁻⁶ for displayed E on the canonical case.
This is numerical implementation consistency, not a convergence certificate.
The [validation report](VALIDATION.md) separates those checks from unfinished
analytical and commercial benchmarks.

Grid, PML and domain sensitivity remain necessary for quantitative engineering.
This release does not claim normalized transmission, S-parameters, mode purity,
converged device performance, or equality between Meep and FDTDX source
amplitudes. The tests reused existing qualified environments and do not establish
fresh installation on another machine. Planned mode studies, broader geometry,
desktop packaging and managed installation remain in [ROADMAP.md](ROADMAP.md).

### Launch and inspect two guided bands

Open [the finite-height wide guide](../examples/finite-guide-two-band.json) in Studio. Under **Studies & results → Edit study**, choose an FDTDX target. **Launch profile** selects the even or odd quasi-TE field. Both accept a signed source amplitude and either propagation direction. **Receiver modes** selects the single fundamental or the even/odd pair. Each sampled plane displays the complex amplitude, signed effective index and power in both directions for each selected band. The native worker checks confinement, effective-index separation, field symmetry and reciprocal overlap before accepting two modes. [FDTDX mode source](https://fdtdx.readthedocs.io/en/stable/api/fdtdx.ModePlaneSource.html) · [Meep mode decomposition](https://meep.readthedocs.io/en/stable/Mode_Decomposition/).

![Signed downstream fields from even and odd FDTDX mode launches beside the corresponding independently solved MPB fields](verification/guide-sheet-two-band.webp)

The 1.50 × 0.50 µm lossless core has index 2.50 and cladding index 1.44. At 18 cells/µm the two signed fields matched independently solved MPB bands 1 and 3, with full transverse electric/magnetic overlaps of 0.9951 and 0.9934. MPB band 2 has a different polarization. The dashed box outlines the sampled core. Each image uses its own peak and the same field gauge. The FDTDX column shows the measured plane at X = +0.5 µm. The full-run powers depend on the source turn-on and propagation delay. Compare signed phase and projected power at the recorded planes.

The CPU Studio example ran 1,039 Maxwell steps. All 16 displayed directional results matched the native values, and independent exported Python and Jupyter executions reproduced all 23 numerical arrays and sampling clocks bit-for-bit. On the single CPU core used for validation, Studio took 299.757 s wall time, including 197.302 s of propagation. The ordinary Studio job limit is 300 s. [Native Studio and replay receipt](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/75e5311a7d17f7f5155b2284a62541e693b06fbf/docs/verification/guide-sheet-two-band-product.json) · [Scientific acceptance criteria](verification/guide-sheet-two-band-protocol.json).

### Two guided modes on NVIDIA

The 1.50 × 0.50 µm example launched its odd guided mode across a finite-height guide with four mode-resolving planes. At 18 cells/µm, two independent RTX runs and their two CPU counterparts each evolved 629,856 cells for 1,039 steps. Every signed field, modal amplitude, eigenbasis and coordinate comparison passed. The largest CPU/GPU relative difference across the 24 individual full-vector plane components was 0.0000742. CUDA elapsed times were 1.829 s for the full recorded interval and 2.974 s for the late interval; compilation took 5.280 s and 3.627 s respectively.

For continuous illumination, **Receive interval → Final optical cycles** stores only the selected final interval for the complex port fields. On this lossless guide the original whole-window far/near odd-mode power ratio was 0.79912. With the final ten cycles it was 1.00055 on both CPU and NVIDIA. The later interval removes most of the effect of the source reaching the farther plane later. Its propagation phase differed by 0.0960 rad from the independently solved MPB odd mode. All volume snapshots and material arrays were bit-identical between the two NVIDIA windows. A narrow 0.50 µm square guide with lower index contrast rejected the requested second quasi-TE mode after its independently measured modal index fell below cladding (1.38103 versus 1.44). [Matched native GPU and CPU fields](verification/guide-sheet-two-band-gpu.json.gz) · [cutoff control](verification/guide-sheet-two-band-cutoff.json).

The two-band test independently tracked the even and odd fields to full-vector MPB bands 1 and 3 on both 18 and 20 cells/µm; its intermediate band was predominantly TM. Full E/H overlaps ranged from 0.99342 to 0.99608. Eight physical launches covered both bands and both directions at both meshes. Two additional native controls checked signed half-amplitude scaling and removal of all modal observers. Five separately acquired late windows covered both propagation directions, both modes, two meshes and an eight-versus-ten cycle holdout. The far/near power ratios spanned 1.00026–1.00265. Changing eight to ten cycles changed the measured powers by 0.0143% and 0.1955% on the two downstream planes and the interplane phase by 0.00134 rad. These are lossless, straight, uniform guide controls. [Two-mesh native fields and MPB comparison](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/bcc35cb6a63d9a0bb8b4dfb9ea53ed54418d5f26/docs/verification/guide-sheet-two-band.json) · [late-window, mirror and group-delay checks](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/d1d7542c7028f52feb5f765a8704fa514e35b551/docs/verification/guide-sheet-final-cycles.json).

Studio also ran the ten-cycle case, displayed the actual 488 samples (58.3624–109.9458 fs), and reopened the saved optical interval. The independently launched worker, Studio, and the Python and Jupyter exports made from each completed run produced six distinct native CPU acquisitions. All 25 arrays matched bit for bit, including the signed four-plane fields and the complete receiver clock. The Studio run took 109.916 s of synchronized stepping. Its exported Python and notebook took 59.217 and 60.060 s. [Browser, exact arrays and six native execution identities](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/75e5311a7d17f7f5155b2284a62541e693b06fbf/docs/verification/guide-sheet-final-cycles-product.json).
