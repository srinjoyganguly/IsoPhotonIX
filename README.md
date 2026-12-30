# IsoPhotonIX

Design a photonic layout in 3D, run it on a local electromagnetic solver and inspect the computed fields. IsoPhotonIX combines a browser or desktop workspace with a Python interface, an explicit choice of CPU or NVIDIA GPU and runnable Python/Jupyter exports.

## Start a project

The local development package includes a project workspace. Open **New project** to start with an empty scene, or **Open project** to import a saved design. Place a component, edit its dimensions, inspect it in 3D, then open **Studies & results**. Open **Find a study** to choose the physical quantity and see which methods accept the current geometry. Under **Studies & results**, select an execution target, check the numerical settings and run. The result belongs to the submitted design snapshot. **Save project file** downloads an editable copy. Recent projects are stored in the current browser profile. [Project format, migration and SDK](docs/PROJECT_FILE.md)

Use **Studies & results → Compare propagation** to check measured guide indices against a phase tolerance and export the comparison. [Offline CLI and Python interface](docs/PROJECT_FILE.md#compare-propagation)

![Editable ring and bus in the project workspace](frontend/evidence/studio-design.webp)

To inspect a cross-section, open **Ring & bus** in Design, choose **Section** in the 3D toolbar and select **Right**. The cut at X = 0 passes through both sides of the ring and the bus. **Orthographic** removes perspective, and **Measure** picks the visible walls or exposed cut faces. Use **Full screen** for a larger view where the browser supports it. These are [display measurements](docs/PACKAGING.md#inspect-a-section), independent of solver meshing.

## Install locally

The tested development platform is Ubuntu 24.04 under WSL2 with Python 3.11. From a checkout with the frontend built, or from a built source distribution, install the application in a Python environment. A wheel includes the compiled interface.

```bash
python -m pip install /path/to/isophotonix-0.14.0a7-py3-none-any.whl
isophotonix doctor
isophotonix web
```

Open the local address printed by the launcher. In **Help → Local engineering guides**, search seven included workflows by component, method or application. Each guide includes a downloadable project and its scientific limits. From the Projects screen, **Open as new project** creates an editable copy. Use `isophotonix desktop` for a dedicated window. If a solver is missing, install its profile with `isophotonix setup meep`, `isophotonix setup fdtdx-cpu` or `isophotonix setup fdtdx-cuda12`. GPU runs require a compatible NVIDIA driver. Existing registered workers can be reused. To build the frontend from source, use the pnpm version pinned in `frontend/package.json`, then run `pnpm install --frozen-lockfile` and `pnpm run build` inside `frontend`. Build the wheel from the repository root with `python -m pip wheel --no-deps --wheel-dir dist .`. [Installation and upgrades](docs/PACKAGING.md) · [Published releases](https://github.com/srinjoyganguly/IsoPhotonIX/releases)

## Choose a study

| Workflow | Available measurement | Evidence |
|---|---|---|
| 2D slab | Meep CPU, optional Meep CUDA or FDTDX. Export the final field and the saved frames. In the current source build open **Reference studies & earlier tools → 2D simulation**. | [Optional Meep CUDA worker](docs/PACKAGING.md#optional-meep-cuda-worker) |
| Finite 3D guide | Meep CPU, optional NVIDIA acceleration for the default Ey sheet, or FDTDX. Inspect [three linked sections](docs/3D_SIMULATION.md#inspect-three-sections-through-the-same-point) and export profiles of each electric component. | [Meep CUDA setup](docs/PACKAGING.md#optional-meep-cuda-worker) · [Starter up to 8,192,000 cells](docs/PACKAGING.md#two-higher-resolutions-on-the-unchanged-starter) · [Extra clearance up to 9,216,000](docs/PACKAGING.md#extra-side-clearance-on-the-nvidia-guide) |
| Finite 3D layout | Meep CPU or FDTDX CPU/CUDA. Inspect signed electric-field components, dielectric samples and an immutable run snapshot. The dipole amplitude is arbitrary. | [3D layout and component guide](docs/LAYOUT_FIELDS.md) |
| Guided ports | Dedicated modal studies measure complex amplitudes at specified port planes. Phase, settling and mesh checks belong to each case. | [Ports and S-parameters](docs/3D_PORTS.md) |
| Periodic diffraction | Inspect fields, signed diffraction orders and normalized power for a periodic TE/TM grating. For a TE cell, compare a saved Fourier result with the independent finite-difference CPU result on the same physical planes. | [Grating benchmarks](docs/PERIODIC_DIFFRACTION.md) · [Paired solver comparison](docs/PERIODIC_FDFD_VALIDATION.md) |
| Design sweeps | Vary physical coordinates, rank measured band performance, and inspect modeled uniform process tolerances with an exact binomial interval. | [Parameter sweeps, uncertainty and batch replay](docs/PROJECT_SWEEPS.md) |
| Calibrated components | Coupler, splitter, multimode joint, ring and grating presets. GPU execution, numerical convergence and agreement with a commercial reference each have their own evidence. Absolute ring powers and grating mesh gates remain open. | [Calibration checklist](docs/CALIBRATED_COMPONENTS.md) · [Commercial comparisons](docs/CALIBRATED_VENDOR_CHECKS.md) |
| Circuit layout | Place and connect components, preview a radius-checked route, exchange process-layer GDS masks, check widths and spacing, and compare a compact two-gap circuit with direct simulation. | [Editing and routing](docs/CIRCUIT_CONNECTIONS.md) · [Mask-to-circuit example](docs/MASK_TO_CIRCUIT.md) |
| Modes and local propagation | Inspect vector E, H and D fields, signed power and effective area for a uniform finite rectangular strip. Other studies cover symmetric slabs, planar steps and tapers, and BeamZ pulses. | [Vector strip modes](docs/STRIP_VECTOR_MODES.md) · [Reference areas](docs/COMPONENT_REFERENCE_CHECKS.md) · [Planar mode matching](docs/MODE_MATCHING.md) |
| Free-space wave optics | Propagate a coherent beam through a pupil in a homogeneous medium on CPU or NVIDIA. Inspect measured intensity, phase qualification and finite-window error. | [Scalar wave optics](docs/SCALAR_WAVE_OPTICS.md) |
| Measured optical materials | Fit tabulated n and k, inspect held-out errors, and use the same causal material in a planar film or finite 3D ridge. Inspect the native field and recover the measured table from the project. | [Measured silicon workflow](docs/MEASURED_MATERIALS.md) · [Dispersive solver qualification](docs/FDTDX_DISPERSIVE_LAYOUT.md) |
| Electrode capacitance | Edit static permittivities and electrode voltages, then inspect signed CPU fields and charge/energy capacitance. | [Electrical workflow and Maxwell comparison](docs/ELECTROSTATICS.md) |
| Mode, cavity and propagation references | Scoped MPB, passive Meep and BeamZ reference workflows are available in the reference workspace. | [Passive cavity](docs/PASSIVE_CAVITY.md) · [BeamZ](docs/BEAMZ_REFERENCE.md) |

## Results, reference data and storage

Export the project, the program or the result bundle. Run passports record solver identity, settings, numerical files and checksums. Python and notebook exports capture the worker implementation when available. [Reproducible exports](docs/REPRODUCIBLE_EXPORTS.md)

Installed builds include compact, coordinate-labelled samples of historical spatial fields and their spectra. New simulations return their native results. For full historical display sampling, import the pinned reference file using `isophotonix datasets import-spatial FILE`. Local state also exposes storage accounting and a preview of eligible cleanup candidates. [Datasets, sizes and safe cleanup](docs/datasets/README.md)

## Project information

[Capability matrix](docs/CAPABILITIES.md) · [Architecture decisions](docs/ARCHITECTURE.md) · [Benchmark index](docs/benchmarks.json) · [Contributing](CONTRIBUTING.md) · [Development status and scientific gates](DEVELOPMENT_STATUS.md) · [Contributor instructions](AGENTS.md) · [Component library](docs/COMPONENT_LIBRARY.md) · [Original demonstration and guides](https://srinjoyganguly.github.io/IsoPhotonIX/) · [Implementation provenance](CODEX_USAGE.md)

IsoPhotonIX application code is MIT licensed. Meep and MPB are GPL-licensed workers, FDTDX is MIT licensed and JAX is Apache-2.0 licensed. Optional NVIDIA software carries its own terms. [Application licence](LICENSE) · [Credits and notices](CREDITS.md)
