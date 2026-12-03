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

An independent transfer calculation reproduced the compact scattering calculation to 3.1 × 10⁻¹⁶. Across the two meshes, the largest change in complex residual was 0.00295. The eight two-port jobs consumed 2,459 native Meep CPU wall-seconds across 32 directional reference and device stages. The largest domain contained 1,140,750 cells. The receipt includes the spatial discretization, time steps, native versions and each stage timing. [Native project and circuit comparisons](verification/fabricated-circuit.json)

A separate check replaced the measured spacer with a 2 µm phase advance from the native port eigenmode index. Four of 20 channel–wavelength comparisons failed on the coarser mesh and all 20 failed on the finer mesh. At 20 cells/µm the largest errors were 0.0651 in modal power and 0.365 rad in eligible phase. Across all five wavelengths a separate 9 µm to 7 µm straight-reference ratio agreed with the independently simulated 2 µm spacer to within 0.00071 rad. The phase computed from the port eigenmode index differed by as much as 0.297 rad. This isolates a propagation-phase discrepancy between the port eigenmode estimate and the time-domain guide. Its dependence on transverse mode domain and grid registration requires further controls. A mesh increase alone did not resolve it. [Native spectra and differential straight-reference test](verification/fabricated-circuit.json)


The installed package regenerated the short-mask project, DRC audit and compact comparison identically to the source checkout. The standalone compact-comparison Python script and its two-cell notebook both reproduced the saved rows exactly. The longer, full-wave Python and six-cell Jupyter replays each ran the four native Meep stages from the archived project. The field volumes and mode-validity masks were bitwise identical. The largest complex scattering variation was 2.50 × 10⁻⁸, with maximum power variation 2.29 × 10⁻⁸ and eligible phase variation below 1.80 × 10⁻⁹ rad. Both passed the native pointwise tolerance, although strict bitwise scattering parity failed. [Installed interface](verification/fabricated-circuit-installed.json) · [Full-wave export replays](verification/fabricated-circuit-native-replay.json)
