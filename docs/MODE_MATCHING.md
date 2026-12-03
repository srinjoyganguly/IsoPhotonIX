# Waveguide steps and segmented tapers

In Studio, create **Dielectric step · eigenmode expansion** or **Segmented taper · eigenmode expansion**, open **Studies & results**, and select **Eigenmode expansion · CPU**. The example excites the fundamental from each port separately. It returns all four complex fundamental coefficients, powers in the other propagating channels and the physical fields for both launches.

Edit section width with **Size Y** in Design. Adjacent longitudinal faces must touch in left-to-right order. The input and output reference planes lie inside their respective terminal sections. The transverse domain edges are physical perfectly conducting walls. Each rectangular cross section extends uniformly along z. These assumptions apply to all results on this page.

## Local program and exports

The solver uses CPU NumPy and the LAPACK library supplied with that environment. A project and a completed job can both be exported as editable Python and a Jupyter notebook. Completed bundles include actual reference arrays, measured software versions and the numerical source snapshot. To inspect a native signed field or channel coefficient without opening Studio, run the CLI in the same installation.

```bash
isophotonix eme example --kind taper --segments 8 --modes 24 --resolution 48 -o taper.json
isophotonix run taper.json --study eme-1 --output taper-run
isophotonix eme results taper-run --port right --component Hx -o taper-fields.json
```

## Physical model

At each wavelength the code solves the centered-difference transverse Helmholtz eigenproblem for tangential electric field Ez. The transverse operator is d²/dy² + k₀² ε(y), with Ez zero at both walls. Its eigenvalues are β². Positive β² gives a propagating mode, and negative β² gives an evanescent mode with positive imaginary β. Relative permittivity is averaged across the actual node interval at a dielectric boundary. A positive real electric profile fixes the fundamental port gauge. The transverse profiles have unit squared integral on the discrete grid.

Each interface matches tangential Ez in the left test basis and Hy in the right test basis. The mode overlap and signed modal admittances define its full bilateral scattering matrix. Cascading scattering blocks propagates evanescent modes in their decaying direction. Both time-harmonic excitations use exp(−iωt), and a positive-x wave accumulates exp(+iβx). Magnetic fields are scaled by vacuum impedance. Propagating modal amplitudes are normalized so that power equals the squared magnitude. The two fundamental coefficients at a given excitation need not exhaust the input power when additional channels propagate. The ports report those channels separately. This follows the mode-matching and convergence principles described in the vendor reference. [Ansys EME method](https://optics.ansys.com/hc/en-us/articles/360034396614-MODE-EigenMode-Expansion-EME-solver-introduction) · [Ansys interface diagnostics](https://optics.ansys.com/hc/en-us/articles/360034917533-Understanding-EME-error-diagnostics).

Internally, a spectrum point must retain every propagating transverse channel. Qualification also checks the electric and magnetic continuity residual, scattering condition number, reciprocity and conservation of total outgoing flux. Phase requires a qualified sample with power above 0.001. A cutoff or singular system has no computed transfer. The physical field panel masks an unqualified selected wavelength. The run archive preserves the raw arrays for diagnosis. Physical transverse metal walls discretize the radiation channels. Open lateral boundaries, finite-height vector modes and continuous longitudinal variation require separate models.

## Numerical checks

The registered width step changes from 1 to 0.5 µm at x = 0, with core index 2.4 in index 1. Its walls are at y = ±2 µm and its reference planes at x = ±1 µm. At wavelengths 1.50, 1.55 and 1.60 µm, independent native Meep FDTD and mode matching at 48 transverse cells/µm differed by at most **0.00461 absolute modal power** and **0.0461 rad** in phase wherever both codes exceeded the weak-signal floor. Meep collected Ez and Hy at the same physical planes and projected them onto analytically normalized finite-wall lead modes. The largest complex-amplitude error against the independent uniform and Fresnel solutions across all tested meshes and bases was 0.00000943. [Predeclared controls](verification/planar-eme-protocol.json) · [Numerical results](verification/planar-eme.json) · [Meep mode normalization](https://meep.readthedocs.io/en/latest/Mode_Decomposition/).

The mesh and basis campaign evaluated 252 wavelength cases. Of these, 162 passed the internal criteria. The 2-to-4 section taper refinement changed fundamental power by 0.01790 and failed the 0.015 tolerance. For 4-to-8 and 8-to-16 sections the differences were 0.000676 and 0.000191. Each segmentation defines a different physical staircase. A complete 47-mode control retained 6 propagating and 41 evanescent channels per side. Its maximum relative interface jump was 1.8 × 10⁻¹⁵. The finite-height and open-boundary device power remain separate validation questions. [Native spectra and separate mesh, basis and segmentation comparisons](verification/planar-eme.json).

Independent two-dimensional Meep field maps were divided by a measured uniform-guide incident amplitude, preserving the physical phase. At 48 cells/µm, all three complex fields, both launches and the junction-only region agreed within 2.17% relative L2 error. The maximum normalized signed axial-power discrepancy was 1.05%. At 24 cells/µm the left-launched signed axial-power discrepancy was 4.13%, exceeding the preregistered 4% limit. The adverse case is retained with all other comparisons. [Field-map protocol](verification/planar-eme-field-protocol.json) · [Measured Ez, Hx, Hy and signed flux errors](verification/planar-eme-fields.json).
