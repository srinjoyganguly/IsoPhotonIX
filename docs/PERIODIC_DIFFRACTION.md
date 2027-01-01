# Periodic diffraction

Use this study to measure how a plane wave distributes power among the reflected and transmitted orders of a periodic, extruded dielectric grating. Dimensions are in µm. Light enters from the high-z side of the drawn geometry. The grating repeats along x and is invariant along y. TE uses electric field Ey along the bars. TM uses magnetic field Hy along the bars. The two homogeneous exterior media extend to infinity.

## Run and inspect a design

1. Start a project with a periodic tooth, a multilevel blazed grating, or a slanted surface-relief grating. For the slanted design, choose its physical period, fill, depth, slant and number of editable slices.
2. Open **Studies & results**, select polarization and execution target, and set the vacuum wavelengths, incidence and number of Fourier orders on either side of zero. Review the geometry check before adding the study.
3. Run the study. Select a native wavelength and a **signed** diffraction order. Inspect the complex amplitude, fraction of incident normal power, phase and lossless power balance. The field map shares the actual Fourier solution and material distribution.
4. Download the project, result or Python/notebook bundle. The completed-run bundle includes the original numerical source and a reference measurement. The local solver must be available in its recorded environment to rerun it.

The amplitude of the incident Ey or Hy plane wave is one at the front material face. Reflection is referenced to the front face and transmission to the rear. Squared amplitude and power fraction differ for oblique propagation or different exterior media. Evanescent orders can have a nonzero field amplitude and zero normal power. The interface masks phase when normal order power is at most 0.01. At an exact cutoff the solver withholds the affected wavelength.

The study accepts axis-aligned rectangular regions, positive real scalar indices and one shared groove medium. A slanted wall is represented by horizontal slices with periodic wraparound at the cell boundary. Refine slice count and Fourier order independently. A cascade of interface scattering matrices handles deep stacks without exponentially growing evanescent propagators. The field is reconstructed inside every layer from both forward and backward waves. The solver describes an infinite periodic cell. Finite-width grating couplers, apodization and fiber overlap need separate simulations.

## Compare the same cell with finite differences

Open a saved Fourier **TE** study in **Studies & results → Compare with finite differences**. Choose the CPU target explicitly, enter 32–192 lateral cells per period and add the study. The companion uses the same editable dielectric boxes, wavelength samples, incidence and front/rear reference planes. Save the project to retain both studies. The finite-difference study has its own settings and job history.

The CPU target can reuse the local Meep worker with NumPy and SciPy installed. A separate SciPy worker can be registered by setting `ISOPHOTONIX_FDFD_PYTHON` to its Python executable before starting Studio.

The scalar Ey equation uses a periodic Bloch boundary across x and outgoing discrete channels in the upper and lower media. The solver admits up to nine increasing vacuum wavelengths, incidence angles up to ±45°, at least eight grid cells per shortest material wavelength and no more than 24,000 physical cells per wavelength. The reported mesh shape and pitch are ordered z, x. The plotted field samples lie at interior cell centers.

After a run, select an order and wavelength to inspect its signed amplitude, normal power and phase. Each wavelength reports the relative algebraic residual and discrete flux imbalance. A grazing order or mismatch between discrete and continuum propagation classifications masks the corresponding wavelength. As with the Fourier study, weak orders with normal power at or below 0.01 have unresolved displayed phase. This measures one periodic, invariant TE cell. Finite-device and fiber coupling require their own launch, geometry and collection model.

The native qualification passed 65 of 69 original checks. At normal incidence, the asymmetric and historical multiorder cells exceeded one or more original mesh or independent Meep tolerances. All 20 supplemental checks at 160 and 192 cells per period passed. The earlier differences remain recorded. The interactive 64-cell asymmetric example at +20° and 1.55 µm gave transmitted order −1 power 0.24882029 and front-to-rear phase −1.73693221 rad. Its saved Python and notebook reproduced all 11 native arrays exactly. [Original checks](verification/fdfd-periodic-independent.json.gz) · [Finer grids](verification/fdfd-periodic-refinement.json.gz) · [Installed Studio measurement](verification/fdfd-periodic-studio.json) · [Code and notebook verification](verification/fdfd-periodic-replays.json) · [Independent acquisition and CLI comparison](verification/fdfd-periodic-cli.json)

## Compare two saved diffraction runs

Open either completed TE result, expand **Compare saved diffraction runs**, choose the other method's completed run, and select **Compare signed orders**. The picker includes jobs in the current project. A completed run ID can also identify a measurement from another local project. Both results must describe the same registered material profile, origin, incidence, exterior media and front/rear faces. The comparison reads the saved measurements and preserves each method's flux normalization.

Choose a wavelength, signed order and output side. Every difference is FDFD minus Fourier. The amplitude ratio is the FDFD magnitude divided by the Fourier magnitude. Signed phase and amplitude ratio require both propagating normal powers to exceed 0.01. The report distinguishes a weak signal, an evanescent order, an absent order, a missing wavelength and a native cutoff. Power, normalized Ey and the two energy-balance residuals remain available where defined.

For the asymmetric two-layer cell at +20°, the two methods gave transmitted order −1 powers of 0.24723876 and 0.24882029 at 1.55 µm. Their signed phase difference was +0.01168718 rad. Across three wavelengths, 16 outgoing order/side points had resolved phases. The largest eligible phase difference was 0.02128798 rad. Independently run homogeneous controls masked the 1.5 µm grazing point in both solvers. [Registered comparison](verification/periodic-pair-protocol.json) · [Signed measurements and cutoff controls](verification/periodic-pair.json) · [Installed Studio and JSON export](verification/periodic-pair-studio.json)

## Reproduce a project from Python or the CLI

```bash
isophotonix diffraction example --polarization tm --device cpu -o blazed.json
isophotonix diffraction slanted --device cpu -o slanted.json
isophotonix diffraction example --polarization te --device cpu -o tooth.json
isophotonix diffraction fdfd-project tooth.json --study-id diffraction-1 --cells-per-period 64 --target fdfd/cpu -o checked-tooth.json
isophotonix diffraction spectrum /path/to/completed/run -o order-fields.json
isophotonix diffraction compare /path/to/fourier-run /path/to/fdfd-run -o compared.json
```

Open the generated project in Studio to edit or run it. The Python entry points are `isophotonix.diffraction.SlantedGrating`, `example_periodic_project`, `fdfd_project`, `read_diffraction_result`. The Python function `isophotonix.diffraction.compare_periodic_runs(fourier_run, fdfd_run)` returns the same comparison JSON as Studio and the CLI. The finite-difference solve uses a SciPy CPU worker. The Fourier CPU study uses NumPy, and its explicit NVIDIA route uses a separate JAX worker. The receipts identify which calculations ran on the selected device and which steps used the host.

## Local target measurements

The TE tooth, TM multilevel design and 24-slice optimized slant ran on the RTX 3080 Ti Laptop GPU with complex128 JAX linear algebra. Across all stored arrays the largest absolute CPU–GPU difference was 4.30×10⁻¹³. Each GPU job was rerun through its exported Python and notebook, and all six passed their recorded numerical checks. The three original CUDA-event intervals were 9.400, 10.929 and 10.024 s. Those intervals include first-use compilation and dispatch gaps. For these small jobs the CPU solve took under 0.1 s. Runtime placement and kernel-only performance are different measurements. [GPU targets and replay timings](verification/periodic-gpu-targets.json) · [CPU baselines](verification/periodic-cpu-targets.json)

## Independent measurements

| Geometry and observable | Published value | IsoPhotonIX | Independent control |
|---|---:|---:|---|
| Ansys initial 550 nm slanted grating, transmitted order −1 | About 0.56 | 0.561362 | Native Meep exact polygon at 256 cells/period gave 0.557481. |
| Ansys optimized geometry, same order and polarization | 0.946904945 | 0.947076940 | Native Meep gave 0.947258157 at 256 cells/period. |
| Tidy3D three-layer glass grating, 416 nm TM, nine transmitted orders | Nine published powers at signed orders −4 through +4 | Maximum absolute difference 0.00088818, RMS 0.00051786 at 63 half-orders | Independent Meep spatial and time convergence are recorded separately, including unsettled windows. |

For the two Ansys designs the last calculation used 64 slices and 47 half-orders. Relative to the independent Meep calculation, the largest difference across propagating order powers was 0.0038805 for the initial design and 0.0020881 for the optimized design. The largest eligible phase differences were 0.01519 and 0.02490 rad at matched physical faces. All nine registered checks per design passed. The vendor data used here support power comparison. Those phase numbers compare two local solvers. [Original Ansys design](https://optics.ansys.com/hc/en-us/articles/15249616943123-Surface-Relief-Grating-for-Augmented-Reality-System) · [Registration](verification/periodic-ansys-slant-protocol.json) · [Per-mesh results, durations and source hashes](verification/periodic-ansys-slant.json)

For the Tidy3D comparison, the model includes the entire finite-depth, 1.866 µm period glass profile. The lower face also borders air. The nine power fractions are compared directly without swapping order labels, fitting a scale, shifting the structure or inferring vendor phase. At 384 cells per period and 640 + 160 µm/c, independent Meep used 384 × 1,317 cells and 5,229.66 CPU worker-wall seconds. The largest propagating-order power difference from the Fourier calculation was 0.000883. Receiver drift was 0.00007205, below the preset 0.0001 criterion. All nine original gates passed. Shorter windows exceeded the drift limit and are retained. [Original Tidy3D notebook](https://www.flexcompute.com/tidy3d/examples/notebooks/GratingEfficiency/) · [Pinned inputs](verification/periodic-tm-blazed-protocol.json) · [Fourier and native convergence](verification/periodic-tm-blazed.json)

## Rotated posts periodic along two axes

Choose **Doubly periodic post** when creating a Studio project. Edit the centred post's width, length, height, in-plane angle or real refractive index. The square period comes from the lateral domain. In **Studies & results**, select **Meep · CPU**, choose the wavelength and mesh, and add the study. **Run periodic polarization** launches x and y polarized sources, each with its own empty reference. Select the incident polarization and received component to inspect a transmitted field plane. Downloaded values include magnitude, phase, physical coordinates, and both complex reflection and transmission matrices.

The calculation uses normal incidence, air above and below the post, periodic lateral boundaries and absorbing layers along z. The period must be below the vacuum wavelength so that only the zero diffraction order propagates in the surrounding air. Matrix rows label the received polarization and columns label the incident polarization. Reflection is referred to the incoming post face. Transmission uses empty propagation between identical planes. The co- and cross-polarized powers for each incident polarization are squared magnitudes. Changing the side length may require a different mesh to give an integral number of lateral cells.

The CLI also supports analytic-film and empty controls. Run `isophotonix diffraction --help` for working examples and export commands. Python and Jupyter exports use the locally selected Meep interpreter. The reference study includes a mirrored post, an aligned post, an empty cell, an analytic film and an independent Fourier-modal calculation. [Registered measurements and tolerances](verification/vector-periodic-cell-protocol.json)

The rotated-post campaign passed all 101 registered numerical checks across five geometries, two Meep meshes, two launched polarizations, and two independent Fourier-order and transverse-sampling refinements. At 50 cells/µm the cross-polarized transmission magnitude was 0.04012. The largest complex transmission difference from the independent Fourier solver for that rotated cell was 0.01271; refining Meep from 25 to 50 changed transmission by at most 0.00253. The analytical uniform-film transmission differed by 0.00205 at the finer mesh. The Python and notebook exports were separately executed from an actual Studio job. [Validation, matched reference planes and measured coefficients](verification/vector-periodic-cell.json)
