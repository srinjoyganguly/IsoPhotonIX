# Fabricate a finite etched waveguide

Choose **Etched strip or rib** in the local Studio, select **Meep · CPU** and preview the geometry. Review the top and base widths, remaining film and sampled-volume change before creating the project. The 3D editor displays the fabrication geometry as editable solids. Under **Studies & results**, run the existing field study to inspect its electric fields and time-resolved vector probe. The completed run exports the configuration, arrays, Python and executable Jupyter notebook.

The optional GDS import accepts one mapped process layer with 1–24 straight, parallel, disjoint rectangular rails with common longitudinal ends. Select both a bare local GDS file and the process JSON. The importer records the original GDS SHA-256, process mapping and selected top cell. GDS coordinates determine the mask widths and length. The mapped material and layer span determine the film index and thickness. The saved fabrication record preserves the normalized process recipe and mask identity. Save the project separately to retain subsequent 3D edits and studies.

## Geometry and sampling

The mask is anchored at the **top** of a lossless constant-index film. Wafer height runs along **+y**, light propagation along **+z**, and the mask width along **x**. GDS x maps to scene z after centring the common end facets. GDS y maps to scene x. The mapped film height is centred at scene y = 0. Both longitudinal end facets are vertical.

For mask width `M`, per-side bias `b`, film thickness `H`, etch depth `d` and angle `θ` measured from vertical, the top width is `T = M + 2b`. The base width is `B = T + 2d tan θ`. Positive angles widen the base. A partial etch retains a finite-width slab of height `H − d`. At full depth only the rail polygons remain. The builder rejects pinches, merges, rails outside the wafer, unsupported masks and geometries that exceed the regular finite-field solver budget.

The design polygon has straight facets at the exact specified coordinates. The time-domain study uses the existing cell-centred Meep staircase dielectric. Each preview reports the signed discrepancy between analytic retained volume and the occupied design voxels. Its 8% indicator grades material occupancy. Phase and radiated power require separate mesh and time tests.

## Reproduce the example

From the repository, run the commands below. The optional GDS route uses the local GDS dependency. The project runs through the registered Meep CPU environment.

```bash
isophotonix fabricate build examples/etched-profile/recipe.json \
  --mask examples/etched-profile/protected-strip.gds \
  --process examples/etched-profile/process.json --target meep/cpu \
  -o etched-rib.isophotonix.json --record fabrication-record.json
isophotonix project validate etched-rib.isophotonix.json
isophotonix run etched-rib.isophotonix.json --output etched-rib-result
```

For a recipe-only design, generate an editable example with `isophotonix fabricate example -o recipe.json` and omit the mask and process arguments from the build command. The Python API is `isophotonix.fabrication.fabricate_profile(recipe, target="meep/cpu", mask=path, process=stack)`. Inputs use µm and degrees. It returns the normalized recipe, canonical project, geometry, analytic dimensions, resource estimate and optional mask provenance. The CLI creates new output files and preserves existing destinations.

## Measured coverage

The nominal centred 625 nm example is encoded at 1 nm GDS database precision. The exported edges round to −312 and +312 nm, giving **624 nm** for the imported rail. All three numerical programs used this measured mask width. With +10 nm per-side bias, 400 nm film, 250 nm etch depth and +15° angle, the top is 644 nm, the base is 777.975 nm and the retained slab is 150 nm. The unetched film is lossless with index 3.48, surrounded by index 1.44 at 1.55 µm.

| Sidewall angle | MPB guided index, 64 cells/µm | Tidy3D local ModeSolver guided index, 64 cells/µm | Absolute difference |
| --- | ---: | ---: | ---: |
| −12° | 2.980358 | 2.969325 | 0.011034 |
| 0° | 3.018299 | 3.007518 | 0.010782 |
| +15° | 3.050100 | 3.041535 | 0.008565 |

Both independent vector modes showed the same increase with angle and passed the preregistered 40-to-64 mesh-change bounds. These are infinite-length guided modes. The Tidy3D comparison used its installed, local double-precision solver. The Ansys example documents a trapezoidal waveguide definition. A matched numerical Lumerical reference for this geometry is still outstanding. [Tidy3D width and angle convention](https://docs.flexcompute.com/projects/tidy3d/en/stable/_modules/tidy3d/plugins/waveguide/rectangular_dielectric.html) · [Ansys waveguide geometry](https://optics.ansys.com/hc/en-us/articles/360034382234-Waveguide-Simulation-Object) · [Qualification protocol](verification/etched-profile-protocol.json)

The three finite 2 µm-long Meep devices produced nonzero Ex/Ey/Ez volumes and sampled point signals. At 24 cells/µm, changing 0° to +15° changed the final field by 21.21% in relative L2 norm. At +15° the native 35 fs runs took 9.38 s on 483,840 cells and 504 steps, and 23.15 s on 1,146,880 cells and 672 steps, on one CPU core. The 32-cell occupied volume was **8.83%** away from analytic versus an 8% gate. Native dielectric relative L1 errors were 16.33% and 13.92% on these two meshes versus 9%. The fitted Ey probe phase moved **−0.3793 rad**, and the observation window ended before three complete post-ramp cycles. The finite-field phase remains unqualified. Both standalone controllers for the coarse +15° job regenerated every native array exactly and the notebook rendered the physical data. [Native measurements](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/bcc35cb6a63d9a0bb8b4dfb9ea53ed54418d5f26/docs/verification/etched-profile-native.json) · [Independent Python and notebook replays](verification/etched-profile-replay.json) · [Installed Studio measurements](verification/etched-profile-studio.json)

A separate static Meep control initialized the same finite coupon at 48 and 64 cells/µm within a cladding-padded smaller box. The production staircase dielectric relative L1 decreased to 8.30% and 6.42%, and the occupied volume errors were +5.83% and +2.20%. A second native, subpixel-smoothed prism gave 12.64% and 7.88% against the same binary occupancy convention. This control advanced zero electromagnetic time steps and cannot establish convergence of the propagated fields. [Prospective static controls](verification/etched-profile-material-protocol.json) · [Native dielectric samples and results](verification/etched-profile-material.json)

## Two measured die means from one wafer

Choose **Etched mask → Starting process** in Studio. Select the centre or edge die, inspect the protected mask, and choose the local execution target. The fabrication download records the original measurement alongside the editable recipe. The following writes the edge-die recipe and its source record to two new files.

```sh
isophotonix fabricate measured-corner --die edge -o edge-recipe.json --record edge-measurement.json
```

The two presets use paired, optically extracted dimensions for a 450 nm mask. Base width and silicon height were 469.34 and 211.58 nm at the wafer centre, and 463.88 and 212.86 nm at the edge. The calculation assumes 85° sidewalls measured from the wafer plane, a silicon index of 3.48 and oxide index of 1.44 at 1550 nm. Width and height stay paired when a preset is selected. The within-die spreads and extraction errors are retained separately. [Xing et al., Table 4](https://doi.org/10.1364/PRJ.6.001008)

Both editable shapes ran in finite-height Meep, with three electric field components, 672 time steps and a 35.024 fs acquisition. A separate full-vector finite-element calculation fitted the actual four silicon edges. Its second-order quasi-TE effective index was 2.325262 at the centre and 2.318231 at the edge. The largest change from 10 to 14 cells through the silicon was 0.000035. Enlarging the transverse window and reversing the triangle diagonal changed either result by less than 0.000000053. The same implementation reproduced the analytical dielectric-filled metallic waveguide mode to within 5 × 10⁻¹⁰ at second order. [Geometry, raw field hashes and numerical controls](verification/measured-die-corners.json.gz)

The first MPB calculation used an effectively infinite silicon prism along the invariant propagation direction. At 256 cells/µm it assigned a silicon-equivalent area of 0.098336 µm² to the centre die, versus the analytical 0.095386 µm². The corresponding edge-die areas were 0.097330 and 0.094777 µm². On exactly the same transverse grids, a finite axial prism covering the invariant plane restored each area within 0.000001 µm². Changing its length from 0.5 to 1 to 2 µm at 96 cells/µm gave identical indices on both dies. Corrected MPB results at 256 cells/µm are 2.325000 and 2.318008, within 0.012% of the independently meshed finite elements. All original results remain in the receipt.

The local Tidy3D staircase solve uses a separate grid. At 640 nominal cells/µm through the core it gives 2.331807 and 2.324648, or about 0.28% above the finite-element results. A first-order extrapolation from 320 and 640 gives 2.324467 and 2.317233. The raw 640-cell values and extrapolated estimates are reported separately. The two observed geometries describe specific wafer dies. Applying them to yield or foundry sign-off requires further measured data. [Independent mesh and material controls](verification/measured-die-corners.json.gz)

## Compare measured cross sections with independent interferometry

A separate benchmark uses three imaged silicon waveguides from Dwivedi et al. at 1550 nm. The middle cross section has a directly labelled 606.7 nm base and 585.0 nm top. The study applies that slope to the 470 and 805 nm devices and uses their measured 211 nm height. All three numerical mesh, transverse-window, polarization and wavelength-difference checks passed. Simulated group indices were 4.253585, 4.045588 and 3.894011. The middle and wide values fell in their reported optical measurement intervals. All three phase indices fell outside. The published figure, caption and optical table give different nominal labels for the middle guide, and the simulated outer profiles use an assumed slope. The calculation uses bulk silicon and fused-silica dispersion. These results quantify transfer accuracy for those assumptions. [Measured sample conditions](https://doi.org/10.1109/JLT.2015.2476603) · [Registered test](verification/independent-sem-index-protocol.json) · [All six comparisons](verification/independent-sem-index.json)

Thirty additional conforming finite-element solves sampled the reported width and height endpoints without fitting the optical measurements. The phase-index intervals overlap only for the middle guide. The group-index intervals overlap for the middle and wide guides. Even the largest sampled narrow-guide phase index (2.348892) and group index (4.262924) fall below the measured lower bounds 2.353 and 4.2697. The source gives no width interval for the middle micrograph, so only its height varied. [Signed index ranges and imaged dimensions](verification/independent-sem-dimension-spread.json)
