# Finite-layout fields and XY sketching

Use **3D design → XY sketch** to draw on the physical layout. Click points for
a polygon prism or a guide centerline. Set the guide width and thickness. Use
sharp joins or a circular corner radius. The preview shows the sampled
boundary before committing it to the scene. Grid snapping applies to pointer
coordinates. Typed coordinates retain their entered values. Undo the last
point, cancel a draft, or commit a shape as one document edit. Select and
drag to move a solid or an intact component, including its named port positions.
You can reopen a polygon outline for vertex edits. [Drawing controls](XY_LAYOUT.md).

![Drawing and inspecting a routed guide](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v09-sketch-route.png)

The catalog has 27 families. A single, centered library taper defaults to its
matched-access-guide study. Other version-2 layouts default to the finite scene.
For a single component, **Open tested … field setup** loads its measured
dimensions, mesh and dipole position into a new undoable design. The service
checks that its compiled permittivity digest still matches the recorded run.
Select **Finite layout · local Ey dipole** explicitly to use this model on a
taper or an older primitive design. **Open finite coupler example** loads two
finite parallel guides. Set the dipole position in µm and choose a solver and
device. Inspect the Ex, Ey, Ez and material slices from the completed run.
Both study settings and saved results export as executable Python/notebooks.

## What the electromagnetic calculation represents

Both solvers consume the complete saved geometry. Boxes, cylinders, rings,
extruded polygons and holes support Z rotations and translations. Each cell
centre samples the shape. Later solids take precedence in an overlap. A void
in a polygon reveals the underlying material. Editing or regenerating a component
preserves its position in the material stack. [Overlap and export check](verification/v09-overlap-edit.json).
Hidden objects still participate.
The computational cell grows as needed for homogeneous cladding and six PML
faces. Every finite guide ends inside the cell. Changes to physical dimensions
or materials create a new study.

The impressed Ey point current drives a ramped sinusoid. The GUI shows its
applied grid position. Recordings use solver-specific source units. The
near-source field depends strongly on grid spacing. These volumes answer where
the field is at the recorded instant. A guided input, normalized output power,
resonator linewidth or lasing prediction needs its own excitation and monitors.

Only constant real isotropic indices in [1,5] participate. Geometry checks
reject shapes or holes that vanish on the requested grid. Every solid must
span at least two cells in Z. The study requires ten cells per shortest
material wavelength, eight per PML and a one-cell source clearance from PML.
The caps are 128 solids, 1.2 million cells and 1.2 billion cell updates.
Minimum checks protect against obvious sampling errors. They do not establish
mesh convergence for a narrow slot, sharp corner or resonant cavity.

With the original cell-centre setting, Meep uses piecewise-constant permittivity with subpixel averaging
off and retains the input raster beside its native sampled dielectric. Values
within homogeneous 3×3×3 neighborhoods are checked independently against the
placed material. FDTDX compares every initialized material coefficient with
the selected discretization and verifies the JAX device before and after
time evolution. Both retain actual coordinates and the source/model settings.

## Verification

The v0.10 qualification executed every tested catalog preset on Meep CPU,
managed FDTDX CPU and managed FDTDX NVIDIA, for **81 field simulations**.
The Meep reruns reproduced all 27 earlier numerical array sets byte for byte.
All 27 FDTDX CPU/CUDA pairs agreed exactly on the sampling time, coordinates
and material buffers. Across families, the largest relative L2 difference was
2.881 × 10⁻⁶ in displayed fields and 3.121 × 10⁻⁶ in native Yee fields. Every
case produced a nonzero field at least 0.6 µm away from the source. These runs
qualify the sampled excitation and field recording of each preset. [Meep runs](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v010-all-family-meep.json) ·
[FDTDX CPU runs](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v010-all-family-fdtdx-cpu.json) · [Matched CUDA runs](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v010-all-family-fdtdx-gpu.json).

- All 27 families completed real Meep CPU field runs. The record includes
  each geometry override, grid, field digest, native material check and field
  peak at least 0.6 µm from the source. Four families used explicitly modified
  dimensions to fit their etches or extent in the local budget. [Family runs](verification/v09-family-fields.json)
- The finite coupler completed in the browser with Meep CPU, FDTDX CPU and
  FDTDX NVIDIA. All nine plane/component canvas samples were checked against
  saved fields on each target. FDTDX CPU and GPU used the same material grid.
  Their full electric-field relative L2 difference was 1.86 × 10⁻⁶.
  [Meep](verification/v09-layout-browser-meep-cpu.json) · [FDTDX CPU](verification/v09-layout-browser-fdtdx-cpu.json) · [FDTDX GPU](verification/v09-layout-browser-fdtdx-gpu.json) · [Repeatability](verification/v09-layout-cpu-gpu.json)
- All three downloaded numerical exports reran their actual workers in Python
  and in an executed Jupyter notebook. All saved array bytes matched for those
  six executions. [Replay record](verification/v09-layout-exports.json)
- An exported hand-drawn scene with a substrate, ring, bus and edited contours
  completed a separate Meep run at 3 µm. Its saved geometry matched the
  browser export exactly. [Sketch solve](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v09-sketch-field.json) · [Sketch interaction](verification/v09-sketch-browser.json)
- All 20 original v0.7 generators matched archived geometry in 60 comparisons.
  All 27 families opened in the browser and reproduced their geometry in
  standalone design code. [Compatibility](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v09-legacy-library-audit.json) · [Design replays](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v09-library-exports.json)

The [vendor review](VENDOR_COMPONENT_COVERAGE.md) separates geometry coverage,
device observables and high-fidelity simulation requirements. The
[published-example comparisons](COMPONENT_REFERENCE_CHECKS.md) use independent
local modal calculations for specific published quantities.

The seven additions were also run on FDTDX CPU and NVIDIA using the same
configurations as their Meep cases. All seven input material digests matched.
CPU/GPU native material arrays and coordinates matched exactly. The largest
electric-field relative L2 difference across the seven was 2.81 × 10⁻⁶ on
the displayed grid. [FDTDX CPU cases](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v09-new-family-fields-fdtdx-cpu.json)
· [NVIDIA cases and comparisons](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v09-new-family-fields-fdtdx-gpu.json).

## Sampling dielectric boundaries

Finite-layout studies support `interface_sampling: "yee-average"` in project study settings or exported configuration JSON. FDTDX interpolates the cell-centred dielectric onto the three staggered electric-field sites. The saved arrays include the three native inverse-permittivity coefficients, the permittivities reconstructed from those coefficients and copies interpolated onto the display coordinates. Meep evaluates the same input raster by trilinear interpolation at its native positions and exports its sampled dielectric. Older configurations retain their original cell-centre sampling. Arithmetic interpolation can restore mirror symmetry while leaving other interface errors, particularly for curved, tilted or high-contrast boundaries. [Meep's Yee lattice and output convention](https://meep.readthedocs.io/en/latest/Yee_Lattice/).

A 24 fs test excites a 3 × 0.5 × 0.5 µm dielectric strip at 1550 nm. Its exact x-reflection symmetry gives an independent reference for the final sampled Ey field. The predeclared left/right contrast limit is 1%. The test records the legacy and interpolated models, a homogeneous control, physically translated strips, and a separate same-grid CPU/NVIDIA comparison of the full native vector field. Reproduce the experiment from the checkout with registered local solver environments. The command writes a new compact receipt and removes its temporary field volumes when it exits.

```sh
PYTHONPATH=src:. .venv/bin/python scripts/verify_project_symmetry.py --data-dir . --output /tmp/isophotonix-field-parity.json
```

The receipt records field-array hashes and measurements, device identity, native CUDA-event intervals and the two grid sizes. These data qualify the tested mirror and device-repeatability observables. Absolute optical power and scattering phase require separate port and mesh-convergence measurements. [Measured results and acceptance limits](verification/project-field-parity.json.gz).
