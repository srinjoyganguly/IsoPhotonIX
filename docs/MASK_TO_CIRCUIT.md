# From a GDS mask to a measured circuit

Open the files in [the example directory](../examples/fabricated-circuit). The measured network contains two copies of a finite-height strip with an air gap and a separately simulated 2 µm straight spacer. The direct reference contains a single bidirectional Meep simulation of both gaps together. All dimensions use µm. These are simulations of ideal drawn masks. The example contains no experimental wafer measurements.

## Compare the saved responses

From the repository root, these commands use the five native wavelengths in the published example. Comparing the saved records requires only the local application and its numerical dependencies.

```sh
example=examples/fabricated-circuit
isophotonix circuit compare-direct "$example/measured-network.json" \
  "$example/direct-two-gap.json" -o comparison.json
isophotonix circuit export-comparison "$example/measured-network.json" \
  "$example/direct-two-gap.json" -o comparison.zip
```

The JSON contains all four complex scattering coefficients per wavelength, signed power and wrapped phase differences, eligibility flags, physical plane separation and originating job digests. The ZIP includes editable input files, the numerical code, Python and a Jupyter notebook. Extract it and run `python compare.py` in a Python 3.11 environment with the included NumPy requirement, or run the cells in `compare.ipynb`. This replay recomputes the compact prediction and compares it with the saved full-wave response.

## Rebuild the finite optical device

Install the local mask tools with `pip install 'IsoPhotonIX[drc]'` in a matching release. Register Meep CPU using the normal setup instructions. Both gdstk and KLayout must be available to the selected mask worker. An existing environment can be selected with `ISOPHOTONIX_DRC_PYTHON`.

```sh
example=examples/fabricated-circuit
isophotonix gds to-ports "$example/long_pair.gds" \
  --process "$example/process.json" --rules "$example/rules.json" \
  --template "$example/template-r16.json" -o device.json --receipt mask-audit.json
isophotonix project validate device.json
```

Open `device.json` in Studio. The 3D scene shows the three physical rails. The study binds them in left, middle and right order. Its port planes lie at x = ±4.5 µm. Select the study and run it on its declared Meep CPU target. The source launches once from each side with independent straight references. Inspect the recorded fields and complex matrix. Download the completed run’s Python or notebook bundle in Studio to repeat the electromagnetic simulation. Alternatively, use the running local Studio queue.

```sh
isophotonix queue submit device.json --study ports-1
isophotonix queue status
```

After the job completes, use its run directory to export a portable compact model. Each row is an outgoing port and each column an excited port. The coordinates and modal basis remain in the model.

```sh
isophotonix circuit model /path/to/runs/JOB_ID -o direct-model.json
```

The same procedure applies to `primitive.gds`, `spacer.gds` and `short_pair.gds`. In a copy of the example network, replace each entry in its `models` dictionary with the compact model for the corresponding isolated device. Keep the connections explicit. A zero-length connection identifies the measured planes without adding phase. A positive connection applies the model’s declared complex mode index over the extra length. Using the measured straight as a component retains its simulated propagation phase and reflections.

## Geometry, mask checks and physical scope

A bare GDS supplies planar outlines. The process stack assigns the layer and datatype, vertical interval and optical material. In this example layer 7, datatype 0 extrudes the core from −0.25 to +0.25 µm with scalar index 2. Air fills the surrounding volume. The template supplies the transverse domain, cladding, mesh, PML, pulse and settling controls. The physical mask supplies the longitudinal extent and all rail dimensions.

The importer accepts one rectangular core, two rails enclosing a centred gap, or three rails enclosing two equal mirror-symmetric gaps. It checks the four actual corners of every boundary, binds every solid, requires matching cross sections and indices, and enforces the finite solver’s sampling and run limits. The double-gap worker supports Meep CPU. The original straight and single-gap studies retain their explicit FDTDX targets.

KLayout checks the exact stream read by gdstk. A complete single-layer deck specifies minimum width, spacing and thickness. Cross sections, port orientations and wavelengths require separate optical checks. Here the drawn width is 0.75 µm, thickness 0.50 µm and nominal gap 0.50 µm. User-declared sample rules require 0.60 µm width, 0.40 µm spacing and 0.45 µm thickness. The supplied 0.30 µm negative control fails spacing. The rules do not represent any particular foundry process. [KLayout Region checks](https://www.klayout.de/doc/code/class_Region.html) · [gdstk physical units and precision](https://heitzmann.github.io/gdstk/library/gdstk.Library.html)

## Scientific comparison

The comparator requires a serial two-port circuit, distinct direct full-device job, matching native wavelength grid, signed modal basis, profile and external orientation. It verifies that the total component plane separations plus explicit connector lengths equal the full-device plane separation. A user comparing new designs must also check the actual mask topology. Equal total length alone cannot establish that two circuits contain the same physical structures. [Meep modal-power normalization](https://meep.readthedocs.io/en/latest/Mode_Decomposition/)

The registered limits are absolute power error 0.035, complex coefficient error 0.06 and wrapped phase error 0.12 rad when both powers exceed 0.02. Below that threshold a stricter absolute complex error of 0.04 applies and phase is omitted. Masked wavelengths remain inconclusive. A physically resolved mismatch yields a failed comparison even when the network solver and independent transfer calculation agree. The original data and observed residuals remain in the report. [Prospective protocol](verification/fabricated-circuit-protocol.json)

Python exposes the same operations through `isophotonix.gds.mask_to_ports`, `isophotonix.circuit.model_from_job`, `compare_direct` and `comparison_bundle`. The CLI and SDK return the same numerical rows.

### Measured double-gap benchmark

All 80 comparisons passed the predeclared primary limits. Each row below covers four complex channels at five native wavelengths. Power is normalized modal power. Phase is a principal difference in radians for the eligible channels.

| Gap centre spacing (µm) | Cells/µm | Largest absolute power difference | Largest eligible phase difference (rad) |
|---:|---:|---:|---:|
| 3.5 | 16 | 0.020758 | 0.061694 |
| 3.5 | 20 | 0.020284 | 0.061110 |
| 5.5, measured 2 µm spacer | 16 | 0.010306 | 0.040353 |
| 5.5, measured 2 µm spacer | 20 | 0.009590 | 0.041844 |

An independent transfer calculation reproduced the compact scattering calculation to 3.1 × 10⁻¹⁶. Across the two meshes, the largest change in complex residual was 0.00295. The eight two-port jobs consumed 2,459 native Meep CPU wall-seconds across 32 directional reference and device stages. The largest domain contained 1,140,750 cells. The receipt includes the spatial discretization, time steps, native versions and each stage timing. [Native project and circuit comparisons](verification/fabricated-circuit.json.gz)

A separate check replaced the measured spacer with a 2 µm phase advance from the native port eigenmode index. Four of 20 channel–wavelength comparisons failed on the coarser mesh and all 20 failed on the finer mesh. At 20 cells/µm the largest errors were 0.0651 in modal power and 0.365 rad in eligible phase. Across all five wavelengths a separate 9 µm to 7 µm straight-reference ratio agreed with the independently simulated 2 µm spacer to within 0.00071 rad. The phase computed from the port eigenmode index differed by as much as 0.297 rad. This isolates a propagation-phase discrepancy between the port eigenmode estimate and the time-domain guide. Its dependence on transverse mode domain and grid registration requires further controls. A mesh increase alone did not resolve it. [Native spectra and differential straight-reference test](verification/fabricated-circuit.json.gz)


The installed package regenerated the short-mask project, DRC audit and compact comparison identically to the source checkout. The standalone compact-comparison Python script and its two-cell notebook both reproduced the saved rows exactly. The longer, full-wave Python and six-cell Jupyter replays each ran the four native Meep stages from the archived project. The field volumes and mode-validity masks were bitwise identical. The largest complex scattering variation was 2.50 × 10⁻⁸, with maximum power variation 2.29 × 10⁻⁸ and eligible phase variation below 1.80 × 10⁻⁹ rad. Both passed the native pointwise tolerance, although strict bitwise scattering parity failed. [Installed interface](verification/fabricated-circuit-installed.json) · [Full-wave export replays](verification/fabricated-circuit-native-replay.json)

## Hierarchical four-port circuits

Use `isophotonix circuit model-from-calibration ACQUISITION -o model.json` to import a complete, settled multichannel Meep measurement. The importer checks per-launch E/H archive identities, native scattering arrays, signed propagation indices, axes and physical reference planes. A native frequency mask follows the model. `circuit reduce-hierarchy NETWORK --placements centres.json -o child.json` exposes a solved subnetwork as a reusable cell. The placement file maps child names to parent x coordinates in µm. Connectors must have the declared length between their actual planes.

`isophotonix gds lvs MASK --schematic pins.json -o result.json` compares hierarchical mask placements and abutting single-layer pins. It checks material at the drawn pin width on the inside of each child, facing directions and declared pairs. Rigid orthogonal placements are supported. A failed comparison writes the mismatched endpoints and returns a failure code. The two-coupler fixture passes with lower and upper guides joined in order. Swapping them in the schematic or cutting away a physical pin fails. Curved routes between separated cell pins need explicit routing extraction.

`circuit touchstone-export model.json -o coupler.s4p --basis coupler-basis.json` writes a Touchstone 2.0 full S matrix with a matched optical sidecar. Import using `circuit touchstone-import coupler.s4p --basis coupler-basis.json -o restored.json`. The sidecar preserves mode indices, physical planes, phase convention and invalid bins. Both two-port orderings and full RI/MA/DB matrices with unit reference are supported. External data require an explicit optical basis and digest. An independent scikit-rf 1.8.0 reader reproduced all 48 native coefficients of the four-port unit. Direct comparison of the complete two-coupler circuit is qualified separately. [Interchange and LVS measurements](verification/multiport-layout-interchange.json) · [IBIS Touchstone 2.0](https://www.ibis.org/touchstone_ver2.0/)

## Public EBeam optical width and spacing

The SiEPIC EBeam public deck subtracts 2 nm from its optical thresholds. With 1 nm database units, its executable rules check silicon (1/0) at 58 nm width and 68 nm spacing, and silicon nitride (4/0) at 118 nm for both. Some comments and output descriptions in that revision disagree with the executable silicon expressions. These measurements compare the actual rule behavior.

Use **Design-rule checks → Load rule deck** with a process mapping for both optical GDS pairs. The Studio angle fields and portable JSON apply each rule’s cutoff independently. Two edges at or above that angle are excluded from that rule. An omitted angle uses KLayout’s 90° default. The optical preset uses 80° for both width and spacing. Positive, exact-limit and negative orthogonal coupons (12 comparisons) and two 85° corners matched the public deck in native batch KLayout. The default 90° setting flags two additional width edge pairs on each slanted coupon. The comparison covers these optical checks. The upstream deck also checks electrical layers, keepouts, boundaries and overlaps. Foundry signoff requires the fabrication provider’s current approved deck. [Loadable optical subset](../examples/ebeam-optical-mask-rules.json) · [Native checks](verification/ebeam-optical-rule-angles.json).

The reference deck is by Lukas Chrostowski and Mustafa Hammood. The SiEPIC project credits Lukas Chrostowski and contributors under the MIT license. [Pinned public KLayout rule deck](https://github.com/SiEPIC/SiEPIC_EBeam_PDK/blob/363fbb52eefa8669100499ab531d3fe7befc4867/klayout/EBeam/drc/SiEPIC_EBeam_DRC.lydrc) · [Upstream license](licenses/SIEPIC-EBEAM-MIT.txt).

The Studio rule editor round-tripped independent maximum angles of 80° (width) and 76° (space) through rule JSON, mask inspection and a project export. Both the downloaded Python program and unmodified Jupyter notebook reproduced the recorded KLayout findings using the registered local geometry environment. [Browser and export receipt](verification/ebeam-rule-angles-studio.json).

### Reproduce the hierarchical coupler example

The supplied mask instantiates the same four-port 3D directional coupler twice. The two internal joins are at x = 0 µm and the four external measurement planes are at x = ±9.5 µm. The network file contains the signed three-wavelength child measurement. Run these commands from the checkout in a writable directory with new output filenames.

```sh
sample=examples/hierarchical-coupler
isophotonix gds lvs "$sample/design.gds" --schematic "$sample/schematic.json" -o connected.json
isophotonix circuit reduce-hierarchy "$sample/network-r16.json" --placements "$sample/placements.json" -o reduced.json
isophotonix circuit touchstone-export reduced.json --basis optical-basis.json -o coupled.s4p
isophotonix circuit export-hierarchy "$sample/network-r16.json" --placements "$sample/placements.json" \
  --mask "$sample/design.gds" --schematic "$sample/schematic.json" -o replay.zip
```

Repeat the LVS command with `swapped-schematic.json` and a new output filename to exercise the deliberate mismatch. The optical basis sidecar records signed port direction and power normalization for Touchstone exchange. The Python and notebook files in the replay archive recompute complex network algebra from the included native child measurements. Full-field agreement of that composition is checked independently with direct finite-height runs. [Independent interchange and layout evidence](verification/multiport-layout-interchange.json)

In Studio, open **Studies & results → Measured optical circuit → Hierarchical circuit**. Use **Check physical pins** to compare the native mask and schematic. Choose the swapped schematic to inspect a failing connection. **Solve hierarchical circuit** displays the complex matrix. Select an input, output and wavelength to inspect a coefficient. Changing a child origin changes its optical reference planes. The original mask and its schematic can be replaced under **Import circuit, mask or schematic**.

**Export circuit Python + notebook** includes the physical placements, network, original mask, schematic and reference result. Extract the archive, then run `python run.py` or execute `network.ipynb` in a local Python 3.11 environment with the included NumPy version. Both write `calculated-model.json`. The independently composed and monolithic devices passed all 48 complex comparisons at each of 16 and 20 cells/µm. Swapping the internal connections failed 24 samples at each mesh. When compared **across** meshes, the monolithic device passed only 20 of 48 samples. The largest differences were 13.316 percentage points in power and 1.846 rad in strong-channel phase. Both acquisitions met the temporal decay criteria. The measured port index changed by up to 0.05306, so agreement with a same-mesh circuit does not establish a mesh-converged physical prediction. [Full-device measurements and browser evidence](verification/hierarchical-four-port.json.gz)

### Check cuts and bridges inside a component

The example uses a version 2 schematic that declares two silicon paths per coupler. The **Physical silicon paths** list in Studio comes from the actual mask. The software checks pin abutments, the path through each child and the assembled top cell. Version 1 schematics retain the original pin-abutment check.

A 50 nm cut inside a rail and a bridge between the two rails both fail even with every pin unchanged. A separate parent-level bridge fails only in the parent. Twelve GDSII/OASIS controls covered these defects, wrong internal paths and a rotated, mirrored positive control. Independent gdstk Boolean geometry reproduced every reported top-level pin partition. Point-only contacts remain separate. The rule applies to paths incident on named pins on the selected layer. [Measured controls](verification/mask-material-paths.json) · [KLayout region connectivity](https://www.klayout.de/doc/code/class_Region.html)

**Inspect the direct 3D electromagnetic field** opens the device midplane at 1550 nm. Meep evolved a separate left-lower excitation for 7,169 steps (747.29 fs, 2,461.04 worker seconds), collected the complex Ey field on 306 × 74 physical samples and remeasured all 12 coefficients for that input. The largest complex difference from its original four-port acquisition was 3.12 × 10⁻¹⁴. The viewer exposes real and imaginary parts, magnitude and physical coordinates at every second x and y sample. **Export direct Meep CPU simulation** bundles the original GDS, the extruded mask polygons, the four physical ports, the native solver code, editable Python and a notebook. The README includes how to collect the full-resolution field. [Native spatial samples and acquisition](https://github.com/srinjoyganguly/IsoPhotonIX/blob/500cc7674372cc04ad97f15508617d5497a688d7/docs/verification/hierarchical-mask-plane.json)

The same full-wave archive is available with `isophotonix circuit export-fullwave-example -o four-port.zip`. Its unchanged Python run and executed notebook each compared all 48 complex amplitudes with the original after independently reacquiring one complete source and device and restoring the other three inputs. The largest signed differences were 5.83 × 10⁻¹² and 1.48 × 10⁻⁷ under the prespecified absolute-plus-relative tolerance. All 10 native E/H field arrays for each freshly acquired launch were byte-identical with its original. The earlier inline projection failed two weak samples on one route. Both original and independently remeasured projections are preserved in the result. [Field hashes, actual stages and numerical replay](verification/hierarchy-native-replays.json)

### Independent four-port GPU measurement

The native FDTDX study imports the two-coupler GDS mask, extrudes the two silicon rails to 250 nm, and excites each one of four guided ports. The core index is 3.48 and the oxide index is 1.45. The reference faces lie 19 µm apart. Each input has its own straight reference at the same source and receiver positions. The 16-cell/µm GPU mesh contains 2,695,168 Yee cells. The four references and four devices completed 37,408 steps in total. Synchronized stepping took 246.43 seconds on an NVIDIA GeForce RTX 3080 Ti Laptop GPU and compilation took another 26.28 seconds. [Actual cell, timing and board records](verification/hierarchy-fdtdx-gpu.json.gz)

At 1.55 µm, light entering the left lower port gives powers of 0.64786 at the right lower port and 0.29482 at the right upper port. Independently projected Meep fields give 0.65351 and 0.28438. Across all four launches and three wavelengths, all 48 power differences meet the absolute 0.035 limit. All 24 weak-channel complex amplitudes meet their absolute 0.04 limit. All 24 strong-channel complex differences exceed 0.06. These paths are also sensitive to the Meep mesh, so the table withholds their phase qualification. The complex coefficients retain their original physical reference planes. Reprojecting the saved six-component GPU monitor fields with a fresh CPU modal basis reproduces all 48 complex coefficients within 6.4 × 10⁻¹⁰. [Native comparisons and independent field reconstruction](verification/hierarchy-fdtdx-gpu.json.gz)

Open **Independent four-port NVIDIA simulation** in the measured hierarchical circuit, select the physical input and output, and download its Python and Jupyter archive. By default both display saved measurements. The Python program accepts an explicit GPU target for a fresh full acquisition using the enclosed sources and GDS. Each resumed stage verifies the identities of the original geometry, physical basis and CPU control. [Archive replay verification](verification/hierarchy-fdtdx-replay.json)

### Two meshes and relative output phase

At 20 cells/µm, the same mask occupied 470 × 140 × 80 cells. Eight independently acquired NVIDIA stages took 540.633 synchronized stepping seconds for 46,760 real time steps, with 17.250 seconds of compilation and 540.771 seconds of CUDA-event time. The CPU recomputed the signed amplitudes from all eight saved field archives to a maximum difference of 3.89 × 10⁻¹⁰. All 12 finite-aperture checks passed. The summed fundamental power was 93.57–95.14% and the integrated net flux over the four apertures was 96.26–97.11% of the reference modal power. [Native measurements](verification/hierarchy-fdtdx-refinement.json.gz) · [Signed flux](verification/hierarchy-port-flux-r20.json)

At the finer mesh, all 48 FDTDX–Meep power differences were within the predeclared 0.035 tolerance. The largest was 0.01397. For lower-left incidence at 1550 nm, the lower-right and upper-right output powers were 0.74787 and 0.18771 in FDTDX, compared with 0.76184 and 0.18044 in Meep. In both solvers, just 24 of 48 individual powers passed the change from 16 to 20 cells/µm. The 24 weak complex coefficients passed cross-solver tolerance. All 24 strong complex coefficients failed and all 48 absolute port phases remain withheld.

The relative phase of the cross output against the through output passed for all four inputs at all three wavelengths. Its largest changes between meshes were 0.04097 rad in FDTDX and 0.04608 rad in Meep. The largest cross-solver difference on the fine mesh was 0.00708 rad, against the registered 0.12 rad limit. Sharing the incident phase reference cancels any common rotation of both transmitted coefficients. The R20 export includes all 48 signed coefficients, 1,920 signed transverse-field samples and the 24 original acquisition source files with checksums. [Relative-phase protocol](verification/hierarchy-relative-port-phase-protocol.json) · [Python and Jupyter verification](verification/hierarchy-fdtdx-refinement-replay.json)

![Measured through powers, signed-matrix changes and relative output phase across the two meshes](verification/hierarchy-fdtdx-refinement.webp)


### Native port-grid and physical guide dispersion

At 1550 nm, the original Meep lead indices were 2.494685 at 16 cells/µm and 2.547224 at 20. The short 500 × 250 nm rectangular prism recovers the complete circuit reference indices within 3.9 × 10⁻¹³ at all three wavelengths. Independent second-order finite elements give 2.551061 at the center wavelength. Their largest index change with window or mesh is 0.000039. Refining only the eigensolver to 64 cells/µm on the original 20-cell Yee geometry makes the center index worse, 2.427064. The nominal 20→28 grid change corresponds to as much as 0.16654 rad over a 19 µm straight section, exceeding the 0.12 rad screen.

On the 52-cell mesh, the requested 104 × 130 transverse samples become 105 × 135 Fourier samples in Meep. Running with two nearby grid-aligned apertures yields 2.550557 instead of 2.489387 at 1550 nm. Both independent aperture choices at 44 and 52 are within 0.000828 of the exact-rectangle finite-element value at all three wavelengths, and they agree with each other within 0.000000336. Changing the solid from a prism to a block did not reproduce that improvement. Strong circuit phase still needs full-device refinement at the original physical planes. [Native measurements, controls and field archive identities](verification/hierarchy-port-dispersion.json) · [Meep port grid implementation](https://github.com/NanoComp/meep/blob/v1.35.0/src/mpb.cpp#L434-L439)

Open **Inspect Meep port sampling** in the measured circuit to try a different resolution or aperture and download the sample counts. The equivalent offline command is `isophotonix circuit port-grid --resolution 52 --aperture-um 2 2.5`. The bounds assume a centered window and equal isotropic Yee and mode resolutions. Applying a candidate width to a different guide requires checking its evanescent field and phase convergence.

The port viewer plots the measured real and imaginary transverse electric field at the selected input, output and wavelength. At 16 cells/µm the cut lies at z = +0.03125 µm, at the first measured Yee point above the mid-plane. Each wavelength shares one amplitude scale across all four ports. The Python download can export all 1,536 complex samples to CSV. Independent integration of the original E × H* fields across the finite monitor apertures gives 95.61–97.24% of the incident modal power across the twelve input–frequency pairs. The four retained fundamental modes carry 93.02–94.29%. Uncollected flux includes paths outside these apertures, and the measurement alone cannot identify its physical origin. [Measured field cuts](verification/hierarchy-fdtdx-ports-r16.json.gz) · [Independent aperture flux](verification/hierarchy-port-flux-r16.json)

### Fabricated-strip dispersion

The starting-process menu includes the three Dwivedi electron-microscope cross sections alongside the Xing die means. Choose 470, 606.7 or 805 nm to preview and edit a fully etched 211 nm strip, inspect its finite extrusion and export the fabrication record. The 585 nm top width is measured on the middle strip. The outer two transfer its sidewall slope. At the nominal wavelength the silicon index uses Li and the oxide uses Malitson. These field presets hold the indices fixed. The independent wavelength study evaluates the bulk dispersion at each wavelength.

A cross-check of Figure 7 found that its lower-panel outer width labels are reversed relative to Table I. Associating the measurements by Table I and the slope of each upper index series gives center-wavelength group-index differences below 0.00190. Using the printed lower-panel width labels gives differences of 0.38318 and 0.38180 for the outer guides. The wide phase marker is 2.67666 against the printed table value of 2.67, which has two decimal places. Local trapezoid modes fall within the digitized marker extent plus one pixel for **1 of 15 phase-index values** and **6 of 9 group-index values**. Native 10 nm and 2.5 nm derivatives at 1550 nm differ by at most 0.000037. [Measured wavelength comparison](verification/fabrication-wavelength-dispersion.json) · [Original study, Figure 7 and Table I](https://doi.org/10.1109/JLT.2015.2476603)

A separate run digitized the upper corner facets drawn in the authors' simulated mode diagram and scaled each outline to the measured bottom width and thickness. The middle guide gives a 483.21 nm flat top in the drawing versus the 585.0 nm horizontal SEM dimension. The two definitions and geometries do not transfer directly. With those facets, all three phase indices still miss Table I; only the 470 nm group index passes. Reversing the finite-element triangulation and increasing the window had negligible effect, and the general cross-section solver recovered its original trapezoid to 3.1 × 10⁻¹⁴ in index. The usable measured presets retain their stated trapezoidal assumptions. [Polygon controls and comparison](verification/sem-faceted-fem.json) · [Geometry extraction](verification/sem-faceted-outline.json)

### Public SiEPIC EBeam mask rules

In Studio, open **Process layers & GDS → Design-rule checks → Public SiEPIC EBeam rules**. Select a bundled passing or failing mask, or upload a GDSII or OASIS layout of up to 4 MiB and choose its top cell. KLayout runs the pinned original public deck locally. The report counts violations across all 13 categories and exposes the first 250 native marker entries with coordinates in µm. Each download contains the native mask, original MIT-licensed deck, observed reference, Python runner and executable notebook.

From a local installation run `isophotonix gds ebeam-drc design.gds --top-cell TOP -o report.json`. Add `--bundle` and specify a new ZIP output path to export a replay. The command returns 0 for a passing mask and 1 when it finds violations. Set `ISOPHOTONIX_KLAYOUT` to the local KLayout batch executable if it is outside the normal installation path. A full local KLayout application is required for this deck.

Native KLayout 0.30.2 found zero markers on the clean controls and exactly one in each of the 13 categories on the deliberate defects. GDSII and OASIS produced identical physical marker coordinates. Both Studio exports reproduced their observed reports exactly in standalone Python and executed Jupyter notebooks. These measurements cover the published deck. The fabrication provider determines acceptance. [Control dimensions, marker coordinates and replay digests](verification/public-ebeam-complete-deck.json) · [Upstream SiEPIC deck](https://github.com/SiEPIC/SiEPIC_EBeam_PDK/blob/363fbb52eefa8669100499ab531d3fe7befc4867/klayout/EBeam/drc/SiEPIC_EBeam_DRC.lydrc)

### Referencing the measured phase to a straight lead

The same two upper-lane launch planes and the opposite terminals are 19 µm apart. We measured a straight transfer independently for each solver, launch and mesh and retained every original device transmission. All 12 straight-reference checks passed, with transmitted power from 0.999665 to 1.000090. Dividing each device transmission by its measured straight transfer removes much of the common mesh-dependent phase. Meep's raw 1.800–1.846 rad mesh differences fall to 0.081–0.171 rad; FDTDX's 2.009–2.050 rad fall to 0.086–0.159 rad. Only 2/12 Meep and 8/12 FDTDX transfers meet the 0.12 rad mesh limit. Cross-solver differences after straight referencing are 0.558–0.576 rad at 16 cells/µm and 0.312–0.320 rad at 20 cells/µm. All 12 at each mesh still exceed the limit.

Open **Measured optical circuit → Hierarchical circuit → Inspect Meep port sampling** to select wavelength, launch, solver pair or mesh change. The guide-phase export includes the actual geometry, runnable native Meep field acquisition, and separate standard-library Python and notebook analyses that recompute all 48 terminal comparisons from the recorded complex amplitudes. The normalized transfer is a diagnostic for this measured path. Absolute circuit phases and weak reflections retain their original qualification. [Registered straight-reference experiment](verification/hierarchy-straight-referenced-protocol.json) · [Measured transfers and all original signed amplitudes](verification/hierarchy-straight-referenced.json)

### Longitudinal grid dispersion

Across 18 uniform-medium Meep observations the exact one-dimensional grid prediction agrees with the measured phase index to within 1.51 × 10⁻⁷. Applying the same longitudinal correction to independent finite-element strip modes still leaves signed phase residuals of −1.044, +2.177 and +1.116 rad at 1550 nm on grids of 16, 20 and 28 cells/µm. The independent finer section changes each prediction by less than 0.00085 rad. All nine strip samples miss the 0.12 rad limit. Longitudinal grid dispersion alone cannot account for the observed error. A direct component-by-component check of the transverse dielectric samples against a translated straight guide would distinguish interface sampling from other residual effects. The Studio guide-phase panel shows both launch measurements and the mean-direction residual at each measured wavelength. [Registered controls](verification/hierarchy-longitudinal-yee-protocol.json) · [Native measurements and numerical predictions](verification/hierarchy-longitudinal-yee.json)

The standalone Python and executed Jupyter exports each reacquired 5,633 native Meep steps. All 16 notebook arrays are byte-identical to the original. In the Python run, one entry in the early backward-mode amplitude changed by 2.73 × 10⁻¹¹. Every compared derived observable and the other 15 arrays agree exactly. [Replay results](verification/hierarchy-lead-native-exports.json)

### Periodic-cell phase of the straight rail

Three independent one-cell Bloch measurements at 1550 nm returned effective indices of 2.581263775, 2.606837951 and 2.579371127 at 16, 20 and 28 cells/µm. They reproduce the independently fitted travelling-guide phase within 0.000027 rad over 19 µm. Doubling the periodic length to two axial cells changed the measured center-sample frequency by at most 5.84 × 10⁻⁹ per µm. The signed time-window, polarization, symmetry and cladding-decay checks passed. Six first-pass homogeneous controls failed because the narrow source was centered on the guide frequency. Retuning only this reference pulse to its independently known continuum frequency recovered Yee dispersion within 2.01 × 10⁻⁹ per µm.

Moving the same 500 × 250 nm prism and its probes by half a transverse cell decreased the phase index by 0.007847, 0.005061 and 0.002861. Each exceeds the 19 µm tolerance of 0.001558 in index. The measured sensitivity to transverse registration helps explain why a longitudinal correction alone cannot qualify device phase. The outer absorbers remain fixed, so the translation also changes their clearance by half a cell. Continuum convergence remains open. Reproduce one fresh signed field calculation with look-up and gates through **Export guide phase Python + notebook** in Studio. The compact native record contains both time-window frequency fits, field-identity tests, timings, and the raw field SHA-256 for every case. [Protocol](verification/circuit-bloch-cell-protocol.json) · [Registered homogeneous holdout](verification/circuit-bloch-homogeneous-holdout.json) · [Three-mesh comparison](verification/circuit-bloch-comparison.json) · [33 native records, gzip JSON](verification/circuit-bloch-native-frequencies.json.gz)

In Meep, the Bloch vector is specified in cycles per unit length. These runs fix it along the periodic propagation axis and infer the positive mode frequency from the slope of the measured complex time trace. The open transverse directions retain the circuit absorber. [Meep simulation parameters](https://meep.readthedocs.io/en/latest/Python_User_Interface/#simulation) · [Meep band-diagram example](https://meep.readthedocs.io/en/latest/Python_Tutorials/Resonant_Modes_and_Transmission_in_a_Waveguide_Cavity/#band-diagram)

A second test removed the vertical mirror for both members of each pair. With the rail centered, every native frequency agreed with the original mirror-symmetric run within 3.34 × 10⁻¹⁶ per µm. A half-cell vertical translation then changed the index by +0.057750, −0.036876 and −0.018810 at meshes 16, 20 and 28. The successive index changes became −0.069053 and −0.009400. Their maximum magnitude reached 251.4% of the centered value. Vertical registration has the larger measured effect, but choosing this offset fails the preregistered test for reducing the mesh error. All 18 unmirrored signed-field controls qualified. [Vertical holdout protocol](verification/circuit-bloch-vertical-protocol.json) · [Measured vertical indices](verification/circuit-bloch-vertical-comparison.json) · [Native per-case checks](verification/circuit-bloch-vertical-native.json.gz)
