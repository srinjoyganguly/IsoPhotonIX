# Finite dielectric tensors and polarization

Studio can simulate finite structures whose refractive index depends on polarization. Choose **Patterned anisotropic guide** when creating a project. In the 3D editor, select a solid and choose **Edit assigned material**. Enter the ordinary index, extraordinary index and optic-axis angles. The starter contains a finite guide with a hole and a separate raised cylinder. Each has its own optical axis.

In **Studies & results**, create a field study, select **Meep CPU**, place the source and point probe, then run. The results contain the three signed electric-field components at the physical probe and measured interior constitutive samples for each tensor solid. Expand **Dielectric tensors** to inspect its full 3 × 3 relative permittivity and the discrepancy between its expected and native inverse. Choose **Export probe trace JSON** to save the fields, coordinates, tensor samples and settings. The completed study’s Python and Jupyter bundle reruns the electromagnetic simulation.

The same starter and field reader are available through the installed CLI.

```sh
isophotonix material uniaxial-example -o crystal-project.json
isophotonix project validate crystal-project.json
isophotonix material probe /path/to/completed/run -o crystal-probe.json
```

Python offers `isophotonix.materials.new_uniaxial_layout_project()`, `evaluate_material(material, wavelength_um)` and `read_layout_probe(run_directory)`.

## Coordinates and optical model

The material is reciprocal, lossless, spatially uniform within the assigned solid and nondispersive. The ordinary and extraordinary principal indices each range from 1 to 5. The polar angle θ runs from +z (0°) toward the x–y plane (90°). The azimuth φ runs from +x toward +y. Both use scene coordinates. A geometry rotation changes the outline; edit the angles separately to rotate the crystal. The director is an unoriented axis, so reversing it gives the same response.

With `u = (sin θ cos φ, sin θ sin φ, cos θ)`, the native solver uses the full relative-permittivity matrix

```text
ε = nₒ² I + (nₑ² − nₒ²) u uᵀ
```

For example, nₒ = 1.5, nₑ = 2, θ = 90° and φ = 45° give εxx = εyy = 3.125, εxy = εyx = 0.875 and εzz = 2.25. Reversing the sign of φ reverses the sign of the xy entries. Meep consumes all six symmetric components. The single scalar in a homogeneous dielectric image is 3 / trace(ε⁻¹). A solid’s editor preview index is nₒ. Both principal indices enter the mesh-resolution guard. [Meep anisotropic materials](https://meep.readthedocs.io/en/latest/Materials/) · [Meep Medium representation](https://meep.readthedocs.io/en/latest/Python_User_Interface/#medium)

The finite solver approximates the geometry with labelled cell-centred voxels and disjoint native cuboids. A sampled location needs a homogeneous 3 × 3 × 3 neighbourhood for its constitutive check. Smaller features can have no eligible interior sample; the result marks that case. Scalar Lorentz and tensor materials can occupy separate solids. Anisotropic loss, dispersive tensors, magneto-optical antisymmetric media, FDTDX tensor evolution and anisotropic modal ports require separate implementations and validation. Wavelength-dependent optical data require a suitable physical material model.

## Finite-structure evidence

At 24 cells/µm, the two-solid guide occupied a 101 × 77 × 58 grid and 68 native material cuboids. Meep ran 648 steps, storing 129 three-component probe samples. The requested probe was (0.75, 0.15, 0) µm, and the actual Ey source was (−0.8125, −0.166667, 0) µm. The largest error across the two inverse tensors was 1.67 × 10⁻¹⁶. The tilted guide took 36.81 CPU wall-seconds, and the identical-outline control with equal ordinary and extraordinary indices took 24.34 seconds. Changing those indices changed the vector time trace by 50.39% in relative L₂ norm. The isotropic geometry itself also generates cross-components, so this difference measures the material effect on an already three-dimensional field. [Finite native runs](verification/uniaxial-finite.json)

The exported Python and executed six-cell notebook reproduced every archived numerical array exactly, including the labelled geometry, sampled inverse tensors and vector fields. Native worker times were 26.18 and 25.36 CPU wall-seconds. A separate run through the installed Studio tested material editing, save/reopen, explicit CPU selection, the native tensor tables, mobile layout and both downloads. [Archived native replays](verification/uniaxial-finite-replay.json) · [Installed Studio run](verification/uniaxial-studio-measured.json)

## Plane-wave controls

The qualification uses a separate vacuum-clad, 1 µm slab. Two normal-incidence runs per case excite the independent transverse polarizations. Matching empty references remove the incident field on the left; the transmitted and reflected polarizations are moved to the physical slab faces. An independent Fabry–Perot transfer calculation obtains the two eigenchannel responses, including both internal reflections and the longitudinal-field constraint. The measured and analytical matrices use rows for outgoing Ex/Ey and columns for incident Ex/Ey. The reader masks phase when either compared power is ≤ 0.005. Native-flux, power closure, transpose reciprocity and the ±45° sign check are separate gates.

At the original finest mesh of 144 cells/µm, all source, flux, power closure and reciprocity checks passed. Only the isotropic case passed every accuracy gate. The aligned case reached 0.03043 absolute complex error against a 0.025 limit. The ±45° cases reached 0.06765 rad in eligible phase error and the tilted case reached 0.08636 rad against a 0.045 rad limit. Both transmit and reflect samples, the coarse meshes and these failed gates remain in the reported record. [Prospective slab protocol](verification/uniaxial-material-protocol.json) · [Original complex Jones measurements](verification/uniaxial-slab.json.gz)

Ansys documents independently rotating a material's constitutive eigenbasis; its LCD example tracks the major/minor axis ratio of transmitted light through a uniform uniaxial layer. Tidy3D's fully anisotropic sphere example instead has three distinct principal permittivities and finite conductivity. Its material and scattering observable differ from these transparent slab controls. [Ansys anisotropic media](https://optics.ansys.com/hc/en-us/articles/360034394694-Creating-anisotropic-optical-materials-in-FDTD-and-MODE) · [Ansys LCD polarization study](https://optics.ansys.com/hc/en-us/articles/360042216294-Polarization-properties-of-a-uniaxial-liquid-crystal) · [Tidy3D fully anisotropic example](https://www.flexcompute.com/tidy3d/examples/notebooks/FullyAnisotropic/)

### Spatial refinement

The extra 288 and 432 cells/µm cases passed every registered gate at all five wavelengths for all five optical orientations. Across all reflected and transmitted channels, the worst discrepancies at 288 cells/µm were 0.01476 in complex amplitude, 0.01073 in power and 0.04282 rad in eligible phase. At 432 cells/µm these fell to 0.00974, 0.00711 and 0.02846 rad. Direct native inverse-permittivity sampling on the aligned slab found that both physical face nodes received the bulk material value for transverse fields. Its integrated transverse occupancy was 1 + 1/res µm on all five meshes. Longitudinal occupancy was 1.00000 µm. This establishes a first-order geometrical contribution to the discrepancy of this sharp, unsmoothed planar construction. No optical thickness or phase was fitted. Each finite component and field observable still needs its own convergence test. [Refinement protocol](verification/uniaxial-refinement-protocol.json) · [Fine native fields and sampled interfaces](verification/uniaxial-slab-refinement.json.gz)

### Comparison with public Lumerical liquid-crystal results

The published LCD.fsp project contains both the optical settings and its original 20-point thickness sweep. Its 550 nm source enters a 1.5-index background at normal incidence with equal coherent Ex and Ey amplitudes. The LC has principal indices 1.5, 1.5 and 1.6 and an in-plane director. Each of the 20 structures was simulated locally with a 3D transversely periodic Meep plane wave at 64 and 128 cells/µm, using its original thickness between 2 and 3 µm. No Lumerical software or cloud calculation was needed. The external input is identified by URL and SHA-256; the original Lumerical project is available from Ansys. [Lumerical reference](https://optics.ansys.com/hc/en-us/articles/360042216294-Polarization-properties-of-a-uniaxial-liquid-crystal) · [Prospective comparison](verification/uniaxial-lumerical-protocol.json)

At 128 cells/µm, Meep and Lumerical selected the same sampled half-wave thickness, 2.736842 µm. Across all 20 thicknesses their largest absolute difference in minor/major ellipse ratio was 0.01070, with RMS 0.00661. The largest Meep discrepancy from independent two-interface transfer theory was 0.00847. The 64 cells/µm run missed that independent accuracy gate at 0.02521 against a limit of 0.025. The original major/minor ratio becomes very sensitive to small phase errors near a linearly polarized output. At the best thickness, Lumerical reported 230.90 and Meep 1,063.21. Both raw values, complex Meep fields, timing, fit-free comparisons and signed residuals remain in the evidence. The Lumerical postprocessor samples the temporal ellipse on 400 optical phases; its discretization and the optical mesh can both affect this extreme ratio. [Measured comparison and all 20 rows](verification/uniaxial-lumerical.json.gz)

## Fit a local polarization ellipse

After a finite field run, choose **Local polarization ellipse**, the ordered projection (xy, xz or yz), and a physical time interval. The reader fits a DC offset and a single harmonic at the source frequency to the actual Ex, Ey and Ez samples. It requires four measured cycles, at least eight samples per cycle, a resolved projected signal, relative residual ≤ 5% and agreement of the two half-window phasors within 5%. A failed fit keeps its diagnostics and omits uncertain ellipse parameters. The suggested interval is the last five source periods.

The reported phasor uses exp(−iωt). Positive normalized S₃ rotates from the first chosen axis toward the second as time advances, viewed from that plane's oriented normal. For xz this normal is −y. The signed minor/major ratio lies in [−1,1]. Near circularity the major-axis azimuth is undefined. The Stokes vector describes the fitted coherent harmonic. Partial coherence, radiation direction and an absolute far-field polarization require different observations.

```sh
isophotonix material polarization /path/to/field-run --plane xy --start-fs 92 --stop-fs 118 -o ellipse.json
isophotonix material polarization-export /path/to/field-run --plane xy --start-fs 92 --stop-fs 118 -o ellipse.zip
```

The stored 45 fs guide fails residual and drift checks on every projection. On a separately acquired 120 fs guide at 16 cells/µm, the first five-period window ending at 45 fs also fails. The final five-period window qualifies on all three planes. Its measured signed minor/major ratios are −0.00739 (xy), −0.62100 (xz) and +0.13270 (yz). A separate real-ellipse singular-value calculation verified each ratio. The CLI and both executed offline export formats preserved both qualified measurements and inconclusive windows. [Native settling and same-run duration control](verification/point-polarization.json) · [Python and notebook replays](verification/point-polarization-exports.json)
