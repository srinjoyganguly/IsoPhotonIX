# Finite 3D passive dispersive fields

Open **Patterned Lorentz guide** in Studio, set the Ey current and electric probe, select Meep CPU and run. This project contains a rotated guide with a through-hole and a raised adjacent cylinder. The objects have the same high-frequency dielectric constant and different oscillator strengths. Inspect a final-volume slice and the sampled electric field at the probe. Both use arbitrary source units. The native source position is snapped to the Ey grid and recorded separately from the requested position. The point probe uses Meep interpolation at the exact requested physical position.

From a local installation with Meep registered, create and inspect the same project with:

```sh
isophotonix material layout-example -o patterned.json
isophotonix run patterned.json --study field-1 --output guide-output
isophotonix material probe guide-output -o probe.json
```

The Python API provides `isophotonix.materials.new_causal_layout_project()` and `read_layout_probe(output)`. The completed run's Python and Jupyter exports include the immutable configuration, material assignment, full electric volume, timestamps, physical probe trace and original numerical implementation.

### Material and geometry contract

Lengths are in µm, time is in fs, and optical frequency and damping use cycles/µm in Meep units. This route supports finite boxes, cylinders, annuli and polygonal extrusions with holes, in-plane rotation and overlapping solids. The later object takes precedence. For a passive Lorentz material, its poles must have positive strength and damping, the excitation must lie inside the declared range, and the optical wavelength, material response, source and PML must meet the grid admission criteria. The solver uses native Lorentz polarization. A reference-preview index alone cannot encode the material response. The finite 3D route requires a Meep CPU target, cell-centre material sampling and an explicit point probe.

The compiler labels every voxel, merges identical labelled regions into disjoint rectangular index ranges and builds native Meep blocks. Compressed multi-block scenes use a floating-point face tolerance of 10⁻¹⁰ cell widths to avoid microscopic cracks between adjacent native rectangles. Stored object labels and permittivity map have `[z,y,x]` order. The permittivity map represents ε∞. For each Lorentz solid with a homogeneous interior, metadata includes a native complex permittivity sample at the study wavelength. Two-cell-thick or occluded objects can lack a homogeneous interior sample. Finite point-source fields do not deliver port-normalized transmission or absorbed optical power.

### Measured qualification

In the patterned guide, both materials' independently calculated complex permittivities agreed with native interior samples within 2.7 × 10⁻¹⁵. A 24-cells/µm run measured 129 physical Ex, Ey and Ez samples on a 101 × 77 × 58 grid in 11.51 s. Weakening both oscillators while preserving all 451,066 object labels and ε∞ samples changed the combined probe trace by a relative L2 norm of 1.614 against the weak control. Both exported entry points reproduced every stored numerical array exactly. The original unpadded fine calculation failed its homogeneous dielectric check. The retained failure and the repair appear in the qualification receipt.

An independent uniform-film control used a fully three-dimensional, transversely periodic Meep cell and a separate vacuum reference. At 128 cells/µm the maximum complex error against the analytical solution was 0.02775. Phase error was 0.04074 rad against a 0.035 rad target, and the maximum difference from the prior 1D calculation was 0.01142 against a 0.010 target. A prospectively registered 192-cells/µm run met all seven criteria, with maximum complex error 0.01854 and phase error 0.02678 rad. Switching off subpixel averaging in the independent 1D calculation reduced the 128-cells/µm complex difference from 3D to 1.90 × 10⁻⁷. This separates interface discretization from dimensionality for the planar control. The patterned guide has no independent vendor scattering reference.

The source, monitor and material APIs are documented in [Meep's Python interface](https://meep.readthedocs.io/en/latest/Python_User_Interface/) and [Meep's material models](https://meep.readthedocs.io/en/latest/Materials/). See the [acquisition protocol](verification/causal-layout-protocol.json), [refinement protocol](verification/causal-layout-refinement-protocol.json), [numerical receipt](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/bcc35cb6a63d9a0bb8b4dfb9ea53ed54418d5f26/docs/verification/causal-layout.json) and [Python and notebook replays](verification/causal-layout-replay.json).
