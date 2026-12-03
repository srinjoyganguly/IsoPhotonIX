# Periodic diffraction

Use this study to measure how a plane wave distributes power among the reflected and transmitted orders of a periodic, extruded dielectric grating. Dimensions are in µm. Light enters from the high-z side of the drawn geometry. The grating repeats along x and is invariant along y. TE uses electric field Ey along the bars. TM uses magnetic field Hy along the bars. The two homogeneous exterior media extend to infinity.

## Run and inspect a design

1. Start a project with a periodic tooth, a multilevel blazed grating, or a slanted surface-relief grating. For the slanted design, choose its physical period, fill, depth, slant and number of editable slices.
2. Open **Studies & results**, select polarization and execution target, and set the vacuum wavelengths, incidence and number of Fourier orders on either side of zero. Review the geometry check before adding the study.
3. Run the study. Select a native wavelength and a **signed** diffraction order. Inspect the complex amplitude, fraction of incident normal power, phase and lossless power balance. The field map shares the actual Fourier solution and material distribution.
4. Download the project, result or Python/notebook bundle. The completed-run bundle includes the original numerical source and a reference measurement. The local solver must be available in its recorded environment to rerun it.

The amplitude of the incident Ey or Hy plane wave is one at the front material face. Reflection is referenced to the front face and transmission to the rear. Squared amplitude and power fraction differ for oblique propagation or different exterior media. Evanescent orders can have a nonzero field amplitude and zero normal power. The interface masks phase when normal order power is at most 0.01. At an exact cutoff the solver withholds the affected wavelength.

The study accepts axis-aligned rectangular regions, positive real scalar indices and one shared groove medium. A slanted wall is represented by horizontal slices with periodic wraparound at the cell boundary. Refine slice count and Fourier order independently. A cascade of interface scattering matrices handles deep stacks without exponentially growing evanescent propagators. The field is reconstructed inside every layer from both forward and backward waves. The solver describes an infinite periodic cell. Finite-width grating couplers, apodization and fiber overlap need separate simulations.

## Reproduce a project from Python or the CLI

```bash
isophotonix diffraction example --polarization tm --device cpu -o blazed.json
isophotonix diffraction slanted --device cpu -o slanted.json
isophotonix diffraction spectrum /path/to/completed/run -o order-fields.json
```

Open the generated project in Studio to edit or run it. The Python entry points are `isophotonix.diffraction.SlantedGrating`, `example_periodic_project` and `read_diffraction_result`. NumPy performs the CPU solve. The separate JAX worker implements the explicit NVIDIA route. Consult the device receipts and implementation versions for any coverage or performance claim. Host configuration, layer construction, validation and serialisation are separate from the numerical GPU work.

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
