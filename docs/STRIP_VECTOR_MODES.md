# Finite-width, finite-height strip modes

A straight, uniform rectangular core supports three-component electric, magnetic and electric-displacement fields. IsoPhotonIX uses the local MPB CPU eigensolver to find the first guided branch in the selected mirror-symmetry family at a specified vacuum wavelength. The propagation axis is x. The core width is its y extent and the height is its z extent. The transverse editor domain sets the periodic simulation supercell. The physical model extends the selected section uniformly along x. A finite coupling gap, bend, film stack or radiating termination requires a different study. [MPB inverse eigenproblem and field conventions](https://mpb.readthedocs.io/en/latest/Python_User_Interface/).

## Run a local study

With the IsoPhotonIX package and registered MPB CPU environment, these commands create a canonical project, simulate it and extract the actual forward power density. The output file and run directory must be new.

```sh
isophotonix guided-modes vector-example --family quasi-TE --resolution 48 --output strip.json
isophotonix run strip.json --output strip-result
isophotonix guided-modes vector-field strip-result --quantity power_x --output power.json
```

The starter uses a 500 × 220 nm silicon cross-section in silica at 1.55 µm. Edit the rectangular core dimensions, core and cladding indices, wavelength, transverse domain and mesh. Select quasi-TE for the Ey-even family or quasi-TM for the Ez-even family. Inspect the intensity, signed forward power density, dielectric, or real and imaginary components of E, H and D. Each exported complex array has axes component, y, z. Position axes are in µm.

## Interpret the fields

The propagation constant is β = 2π n_eff/λ₀. The stored phase convention is exp(iβx−iωt), with the cross-section at x = 0. Both fields and displacement share a single phase reference. The largest sample of the selected dominant electric component has positive real amplitude. The area integral of ½ Re(E × H*) along x is one in the solver’s power units. Electric intensity is I = |Ex|² + |Ey|² + |Ez|². The effective mode area is (∫I dA)²/∫I² dA. The transverse mesh has no duplicated periodic endpoint.

The Ansys MODE FDE Mode List uses the same effective area formula. The separate Ansys FDTD analysis-group example divides integrated electromagnetic energy density by its peak. Our independent receipt also evaluates that second quantity for this lossless, nondispersive medium using E, physical displacement D and H. The two quantities can differ substantially for a high-contrast strip. We compared numerical fields and effective areas against the published Tidy3D silicon strip and our independent local Tidy3D calculation. The Ansys sources document observable definitions; we have no matching Ansys numerical result for this geometry in this comparison. [Ansys MODE area and polarization definitions](https://optics.ansys.com/hc/en-us/articles/360034396734-FDE-solver-analysis-Mode-List-and-Deck), [Ansys FDTD energy-density analysis group](https://optics.ansys.com/hc/en-us/articles/360034395354-Calculating-the-effective-mode-area-of-a-waveguide-mode), [Tidy3D published example](https://www.flexcompute.com/tidy3d/examples/notebooks/WaveguidePluginDemonstration/).

## Measured qualification

The two fields below use the actual 160-cell/µm MPB results. The white outline marks the core. The graph retains every registered mesh and the shaded ±1% acceptance interval for the published area.

![MPB quasi-TE and quasi-TM intensity maps and mesh-dependent differences from the published Tidy3D mode areas](verification/strip-vector-modes.webp)

| Family, 160 cells/µm | Local n_eff | Printed Tidy3D n_eff | Local area (µm²) | Printed Tidy3D area (µm²) | Area difference vs printed | Area difference vs local Tidy3D r150 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| quasi-TE | 2.447395 | 2.446245 | 0.190493 | 0.191455 | −0.502% | −0.035% |
| quasi-TM | 1.784695 | 1.789569 | 0.342447 | 0.356082 | −3.829% | +0.562% |

Each of 19 acquired native studies passed independent checks on signed forward power, field area and fractions, projected curl H versus D, and divergence of H. The 1.4 µm quasi-TM supercell had 2.85% of its intensity in the edge strips and was correctly marked unqualified. The limit is 0.5%. The larger 3 µm and 4 µm windows passed the registered domain-sensitivity criteria.

The primary campaign passed 44 of 48 gates and the higher-mesh campaign passed 29 of 34. The quasi-TM area changed 1.32% and 1.48% between 96→128 and 128→160 cells/µm, exceeding the 1% convergence limit. The published quasi-TM area remains unresolved. Interchanging y and z at r160 passed the strict index and area symmetry checks for quasi-TM. Quasi-TE retained a 0.00127% index and 0.01169% area difference at near-identical intensity overlap. The complete sampled inverse dielectric tensors agreed under that interchange within 3 × 10⁻¹⁷ at 206 physical r48 and 698 physical r160 core, cladding and interface-neighbour sites. That check supplies no evidence for a direction-dependent material tensor on those sites. [Primary protocol](verification/strip-vector-modes-protocol.json), [primary results](verification/strip-vector-modes.json), [refinement protocol](verification/strip-vector-modes-refinement-protocol.json), [refined results](verification/strip-vector-modes-refinement.json), [native tensor control](verification/strip-vector-inverse-tensor.json), [independent Tidy3D fields](verification/strip-mode-area-refinement.json).

A qualified single-grid mode passes its frequency, polarization, symmetry, physical sample, energy velocity and edge-intensity tests. Component fractions include the longitudinal Ex contribution. The energy velocity check uses a lossless, frequency-independent dielectric. Wavelength derivatives of measured material dispersion, group delay in a dispersive silicon guide, loss, Q, and exact cutoff are outside this study. For design decisions that depend on area or weak confinement, compare adjacent grids and at least one larger transverse supercell for the actual geometry.

## Offline replay

The installed Studio’s quasi-TM result was exported and run independently as a standalone Python script and an executed Jupyter notebook. Both recomputed all seven arrays using the saved native code and the same MPB CPU versions. The two replay archives were byte-identical to each other. Relative to the original GUI job, the axes and epsilon were exact, the largest field difference was 2.46 × 10⁻¹³ in D, the effective index changed by 6.66 × 10⁻¹⁶ and the area by 5.00 × 10⁻¹⁶ µm². The notebook executed six code cells and rendered the measured mode. The reader independently checks the reported propagation constant against the sampled H and D fields through Maxwell’s curl equation. [Executable export verification](verification/strip-vector-modes-replays.json).

## Inspect fields and export native profiles

In **Studies & results**, choose electric intensity, signed forward power, permittivity, or the real part, imaginary part, magnitude or phase of any E, D or H component. The numerical cursor reports the native value at its physical y–z sample. Grey phase samples fall at or below 0.0001 of the peak magnitude of the entire corresponding vector field. The full native complex samples are retained in the run and its Python and notebook export. The phase zero is the dominant electric component at its amplitude maximum. Individual modes have their own phase gauge.

**Fixed across runs** keeps a positive scale maximum for that physical quantity in the local browser. Signed data use equal positive and negative limits and phase uses a fixed cyclic range from −π to π. Turn on **Show designed core boundary** to overlay the physical rectangle on the measured field. Use **Inspect a full-resolution line cut** at the cursor to inspect or export every native sample along y or z, including when the displayed map has been subsampled. The CSV includes physical coordinates, units, qualification and a resolved-value flag. Unresolved phase samples have an empty value.

```sh
isophotonix guided-modes vector-cut strip-result --quantity Ez_phase --axis y --at-um 0 --format csv --output strip-y.csv
```

An independent readout check used the saved 96, 128 and 160 cells/µm fields and a new 4.375 × 2.75 µm transverse window. For that rectangular run MPB returned 420 y samples and 270 z samples. Studio displayed every third y and every second z sample. Every original coordinate and resolved field value in 72 native cuts and CSVs, including lines through planes omitted from the preview image, agreed with direct indexing of the complex solver arrays. The 1.065 s rectangular solve kept its own native grid and the measured phase-support masks for E, D and H. [Preregistered independent controls](verification/strip-vector-cut-audit-protocol.json) · [Native readout results](verification/strip-vector-cut-audit.json)

### Integrating across a discontinuous field

The native field viewer also computes an interface-integrated area from the saved, colocated complex E and D vectors. For each transverse cell touching a dielectric face, it interpolates tangential E and normal D, obtains normal E from the physical permittivity on each side and integrates the squared and fourth-power field on rectangles split at the exact boundary. The GUI and the Python field reader retain the historical nodal area alongside this derived quantity. It applies to a centered rectangular isotropic strip. Three corner treatments are available in the returned `derived_interface_area_um2` map.

| Cells/µm | Native nodal area (µm²) | Interface-integrated area (µm²) |
|---:|---:|---:|
| 100 | 0.350846 | 0.338002 |
| 150 | 0.339258 | 0.338405 |
| 200 | 0.344712 | 0.338610 |
| 250 | 0.339032 | 0.338722 |
| 300 | 0.342723 | 0.338749 |

All five results used native subpixel size 3 and the same 3 µm window. Moving the physical faces from a node to half a grid step explains much of the historical nodal oscillation. The largest adjacent change in the reconstructed area was 0.120%. Enlarging the window to 4 µm changed the area by about 0.013% at both tested meshes. Subpixel sizes 3 and 7 agreed, while size 1 gave substantially different indices and areas. The largest corner-convention spread was 0.168%. The third- and fourth-order integrals agreed to rounding, and separate tests reproduced analytic normal-displacement and tangential-field slab integrals.

The finest interface estimate lies 0.524% below the local Tidy3D value of 0.340535 µm² and 4.87% below the printed example value of 0.356082 µm². The 1% local comparison passed. The printed comparison remains open. Both are kept distinct since the same printed vendor number and its locally reproduced value differ. The material model, geometry and acceptance limits were fixed before these measurements. [Eleven native MPB runs](verification/strip-interface-area.json) · [Registered integration method](verification/strip-interface-quadrature-protocol.json)

An independent second-order conforming finite-element solution integrated all three complex electric-field components on each side of every interface. Its quasi-TM area was **0.338956 µm²**, 0.0611% above one-sided MPB and 4.81% below the printed Tidy3D example. Its quasi-TE area was 0.190383 µm² and met the printed 1% tolerance. The last TM mesh change was 0.025% and the separate window plus reversed-triangulation change was 0.0016%. A rectangular metallic guide reproduced its analytic effective area to 0.000015%. Omitting the longitudinal component would give a different TM observable, 0.328651 µm². [Independent fields, quadrature and control](verification/strip-area-independent-fem.json)

### Default observation grid and the discontinuous electric field

The published Tidy3D strip uses a 500 × 220 nm core at 1550 nm and prints quasi-TM area **0.35608204 µm²**. A crossed numerical control held each of six actual local complex fields fixed and independently applied each of six original readout grids. The 120- and 150-resolution fields gave **0.353379 and 0.357084 µm²** on the default resolution-15 grid. Their native area integrals were **0.336594 and 0.340535 µm²**. Conservative transfers of both intensity moments preserved the native values to the registered precision. Both coarse readouts fall within 1% of the printed value. Their 1.0375% difference leaves the two-source repeatability criterion open. [Vendor example](https://www.flexcompute.com/tidy3d/examples/notebooks/WaveguidePluginDemonstration/) · [Registered crossed observations](verification/strip-observation-grid-protocol.json) · [All 36 measured-field and grid combinations](verification/strip-observation-grid.json)

An independent full-vector conforming finite-element calculation found 68 default-grid nodes on the four silicon faces. At these nodes the normal electric field has different physical limits in the two dielectrics. Before sampling the FEM fields we fixed an equal-quadrant field average and two offset controls. On the finer mesh the quasi-TM readout was **0.359028 µm²**, **0.8272% above** the printed number. It changed by 0.0803% between the two FEM meshes. The separately integrated physical field area was **0.338956 µm²**. Sampling only the silicon side or the cladding side gave 0.363181 or 0.321860 µm². The equal-quadrant quasi-TE area was 0.191396 µm². These measurements establish that interface sampling can account for the size of the discrepancy. The public scalar values do not establish which convention produced them. [Registered independent experiment](verification/strip-interface-observation-protocol.json) · [Physical meshes, both offsets and comparison gates](verification/strip-interface-observation.json)
