# Portable IsoPhotonIX projects

An IsoPhotonIX project stores one editable scene and one or more named studies. A draft can have no studies. A study binds its model, parameters and selected solver to that scene. A geometry edit changes subsequent runs. Selecting a completed run shows whether the current compiled study inputs still match its saved inputs. Fields, numerical results and completed-run code exports retain the original inputs even after editing.

Choose a starter under **Projects**, edit the solids under **Design**, then use **Studies & results** to select a model that admits the scene. Current studies include finite-volume fields and ports, material films and cavities, guided slab modes, planar pulse propagation, periodic diffraction, scalar wave optics and finite-wall eigenmode expansion. Each study guide describes its dimensionality and independent comparisons. [Materials and heat](CAUSAL_FILM.md) · [Cavities](DBR_CAVITY.md) · [Scalar wave optics](SCALAR_WAVE_OPTICS.md) · [Periodic diffraction](PERIODIC_DIFFRACTION.md) · [Mode matching](MODE_MATCHING.md).

## Offline tutorial projects

Open **Help** to find a walkthrough by method, component or experience level. Each guide provides objectives, model limits and ordered steps. Download the source guide or its editable starter, then open the project through **Open project**. Review the saved study and its execution target before running it. The mask example opens in Design with a two-layer process stack.

The local API also serves this catalog at `/api/guides`. Each registered document and project has a relative download URL, byte length and SHA-256. The original project-authored guides and examples use the repository license. The silicon ridge retains its measured optical table, source publication, transcription digest and data license. [License](../LICENSE) · [Credits and material-data attribution](../CREDITS.md)

## Create, import and run

Use a new output filename for each CLI create/import operation. The CLI refuses to overwrite an existing design.

```bash
isophotonix project new --name "Coupler" -o coupler.isophotonix.json
isophotonix project import layout-config.json -o migrated.isophotonix.json
isophotonix project validate migrated.isophotonix.json
isophotonix run migrated.isophotonix.json --study field-1 --output my-field-run
```

The new command creates a blank scene. An imported finite-layout configuration includes one study named `field-1`. Importing an earlier geometry draft preserves its objects, material assignments, component IDs, port connections and geometry schema, with an empty studies list. Repeating an import of the same normalized input gives the same project ID. An imported finite-height straight/gap modal configuration becomes a version 2 project with the `ports-1` study. The earlier native `waveguide-3d` file becomes a `guide-1` study. It keeps its original lossless guide, optional substrate, excitation, boundary conditions and selected Meep/FDTDX target. The saved configuration can still run directly through `isophotonix run`. For this model, Meep uses a finite Ey current sheet and FDTDX uses a directed E/H plane. The amplitudes of these sources have separate normalizations. A file containing multiple studies requires an explicit study ID for execution.

A saved finite-height two-port result can inspect its measured S-parameter powers for sampled peaks, dips, linewidths and spectral Q. The same inspector opens recorded ring spectra from Studies & results. [Measurement and standalone export](SPECTRAL_RESONANCES.md)

## Choose a physical measurement

Open **Find a study** from any project and choose the quantity you need. The check reads the actual scene, bound solids, materials and settings. A saved study that passes its native input validator opens directly in **Studies & results**. A rejected one shows the original validation reason. **Return to design** keeps the current scene available for editing.

For a new study, the guide checks example controls against your geometry. It can recover terminal strips from their physical end faces, distinguish a full-width substrate and fit free-space observation planes within an empty bench. Review the proposed ports, dimensions and material assumptions in the study form, then choose an execution target. Browsing these choices starts no solver process. Selecting a target in a field or modal form probes only that target. A passing input check establishes that the model accepts the scene. The subsequent run supplies measured fields and numerical qualification.

The choices cover full 3D fields, guided transmission and reflection, slab modes, periodic diffraction, homogeneous scalar propagation and electrostatic capacitance per length. A finite-height waveguide, a two-dimensional dielectric step and a homogeneous optical bench impose different boundaries. The guide identifies those assumptions alongside each result.

From a shell, `isophotonix project recommend design.json --quantity diffraction` returns the same geometry checks as Studio. In Python, call `isophotonix.project.recommend_studies(project, "diffraction")`. The result lists matching saved studies and prospective measurement routes, along with limits and any input errors. Neither entry point starts a worker. To compare models on an existing Fourier TE cell, add a finite-difference study from the saved study or the CLI. [Finite-difference study and replay](PERIODIC_DIFFRACTION.md#compare-the-same-cell-with-finite-differences)

## Editable file and execution snapshot

Version 1 has the top-level fields `schema` (`isophotonix-project`), `schema_version` (integer 1), `id`, `name`, `geometry` and `studies`. Each study has an `id`, a `name` and a `settings` object. The settings follow the finite-layout `layout-3d` schema version 6 with the geometry supplied by the project. Lengths are in µm, duration is in fs, and positions use the geometry's Cartesian x/y/z axes. The project reader accepts at most 4 MiB of JSON and 64 uniquely identified studies. Duplicate JSON keys, non-finite numbers, unsupported versions and unknown fields fail validation. Project documents contain data only.

IsoPhotonIX allows structural validation and saving of an unfinished design. Compiling a study checks the current physical geometry, source, grid and simulation budget. The job submit route checks the explicitly selected target. Meep uses CPU. FDTDX supports a configured CPU or NVIDIA GPU. MPB, Fourier-modal diffraction, BeamZ, angular spectrum and eigenmode expansion each use the device choices supported by their study. A project can also retain a process stack and GDS cell hierarchy.

## Two-port scattering from the editor

Choose **New project → Starting geometry → Two-port waveguide gap**, then **Studies & results → New two-port study**. Bind the left and right core solids and, for a layered guide, the substrate. Choose an available **Execution target**, check the reported physical gap, port planes and aperture, and apply the study. The gap is set by the two guide ends in the editor. A single core supports a straight guide. Editing or deleting a bound solid causes the next compilation to validate that geometry.

Project version 2 stores the shared geometry once. A two-port study uses the `waveguide-ports-3d` settings schema version 4 with the IDs of the bound solids. Lengths are in µm. A run launches reference and device simulations in both directions, then exposes four complex S-parameters, qualified phase samples, the convergence record and measured field slices. **Export code** from the completed run preserves the worker source and exact project. The finite-height port model currently requires a straight x-oriented guide or a centered axial gap with matching rectangular cross sections and compatible lossless materials. Additional solids and unsupported material models produce a validation error. Earlier field-only projects remain readable. [Measured Studio view](verification/project-modal-studio.webp)

## Local Python API

```python
from isophotonix.project import read_project, save_project

project = read_project("migrated.isophotonix.json")
project.name = "Coupler mesh study"
config = project.compile("field-1").model_dump()
print(config["solver"], config["device"], config["source_um"])
save_project(project, "coupler-study.isophotonix.json")
```

Opening and compiling use the Python controller offline. Launching a study requires the corresponding local solver environment. To update an existing file atomically from Python, pass `overwrite=True` to `save_project`. The default creates a new file exclusively.

## Local HTTP API

Send JSON with `Content-Type: application/json`. The path study ID selects one study in the posted document.

| POST route | Request | Response |
| --- | --- | --- |
| `/api/projects/new` | Object with `name` and optional `geometry` | New version-1 project |
| `/api/projects/validate` | Project, earlier scene or finite-layout configuration | Normalized project |
| `/api/projects/{study_id}/config` | Project | Validated execution configuration |
| `/api/projects/{study_id}/export` | Project | Offline project, study configuration, Python and notebook ZIP |
| `/api/projects/{study_id}/jobs` | Project | Existing local job protocol, including the selected study and project digest |

Use `GET /api/projects/{project_id}/jobs` for this project’s runs, sorted newest first. Supply `limit` (1–100) and `offset` to page through summaries. Fetch the existing individual job URL to inspect its full configuration, fields and result passport.

CLI project runs and API job submissions write the exact normalized project to `project.json` in the run directory alongside `config.json`. The CLI writes `project-origin.json`. API jobs record project ID, selected study ID and project SHA-256 in the job record and passport. The result ZIP includes the saved project. Reproduction exports include the portable `project.json`, standalone `study.py`, notebook and frozen physical configuration. The project digest identifies the submitted document, including its name and companion studies. Scientific accuracy requires separate numerical checks.

## Guided modes of a symmetric dielectric slab

Choose **Guided modes of a dielectric slab** when creating a Studio project. The core is a centered, lossless box. Its **Size Y** gives the physical thickness and the domain Y extent sets the finite cladding span. The slab extends indefinitely along the propagation direction x and the invariant direction z. Under **Studies & results**, select TE (Ez) or TM (Hz), cladding index, wavelength samples, number of orders, resolution and **MPB · CPU**. Study settings use schema version 11 in project format version 2.

The spectrum reports the propagation index, group index from MPB's group velocity and the squared scalar-profile overlap against the open-slab solution. Each E/H pair has unit integrated forward power per unit invariant width. Select an order and wavelength to inspect the real or imaginary part of any measured Cartesian component. A branch at cutoff has no bound field. A guided branch whose estimated evanescent amplitude at the boundary exceeds 0.003 needs more transverse cladding. Other failed comparison gates keep the native values visible. This study measures transverse modes. Its field-overlap matrix describes modal orthogonality within one cross section.

```bash
isophotonix guided-modes example --polarization TM -o slab.isophotonix.json
isophotonix run slab.isophotonix.json --study modes-1 --output slab-run
isophotonix guided-modes spectrum slab-run --sample 2 --order 2 -o spectrum.json
```

The optional native environment is available through `isophotonix setup meep`. The Python interface exposes `SlabModeStudy`, `slab_project` and `read_mode_result` in `isophotonix.modes`. The completed Studio export includes Python, a runnable Jupyter notebook, the original project and the complex vector fields. [Studio verification](verification/slab-modes-studio.json) · [MPB, finite-difference and published controls](verification/slab-modes.json.gz) · [Independent signed FDTD propagation](verification/slab-modes-fdtd.json) · [Local Tidy3D mesh comparison](verification/slab-modes-local-tidy.json.gz)

## Compare propagation

In a project, open **Studies & results → Compare propagation**. Enter two measured positive real phase indices for the same guide, fundamental mode and vacuum wavelength. Set the physical path length and your phase tolerance. Select the qualification checkbox only when both measurements passed their original checks. **Open comparison file** imports multiple cases, including other explicitly named mode branches. **Export CSV** preserves each index, its source qualification and its comparison result. **Save input JSON** keeps the exact input for offline replay.

The signed, unwrapped phase difference is `2π L (n_case − n_reference) / λ`. Enter both length L and vacuum wavelength λ in µm. A difference of one full optical cycle is 2π radians. Passing certifies the specified pair at that length and tolerance. Unqualified source data yield an inconclusive row and blank numerical differences. Both records must identify the same physical guide, guided mode and wavelength. Use a separate pair for each quantity that changes.

```bash
isophotonix compare-propagation comparison.json
isophotonix compare-propagation comparison.json --format csv --output results.csv
```

From Python or a notebook, `from isophotonix.propagation import read_propagation, compare_propagation` exposes the same calculation. `read_propagation("comparison.json")` evaluates a file. `compare_propagation(document)` accepts its decoded object. The local Studio posts the same JSON to `/api/analysis/propagation`. Inputs use schema `isophotonix-propagation-comparison`, integer version 1 and a `comparisons` list. Each row carries `id`, `propagation_length_um`, `phase_tolerance_rad`, `case` and `reference`. Each measurement carries its `name`, `guide_id`, `mode_id`, `wavelength_um`, `n_eff` and boolean `qualified`. An unqualified measurement may have a null index and an explanatory `reason`.

Open the [120 measured comparison inputs](verification/straight-registration-comparison-input.json.gz) in **Compare propagation**. Studio, the command line and the Python reader accept JSON or a single gzip member, with 4 MiB limits on both the file and the expanded JSON. The [published plain JSON](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/2b85b00dad4e5c6c7a0f470ab61130efb898aaa1/docs/verification/straight-registration-comparison-input.json) has identical content. Run `gzip -cd docs/verification/straight-registration-comparison-input.json.gz` to read the original offline. The paired results use actual orthogonal, mesh and fractional-position waveguide runs. Each row gives its path length and tolerance. Search by comparison, guide or mode. Select **Failed** and **Largest |Δ phase|** to investigate the largest absolute phase differences first. Signed bars use one scale across all pages. The shaded band spans the row’s allowed interval. Unqualified pairs have no bar. Both downloads retain the full input order even when the view is filtered. [Studio view](../frontend/evidence/propagation-comparison.webp)

## Schedule local project studies

Open **Studies & results → Schedule a study**, choose a priority and optionally a prerequisite from the same project, then select **Add to local queue**. **Cancel run** operates on the selected waiting or active job. The ordinary Run action retains its immediate-admission behavior. The local queue stores up to 32 waiting project studies, with one active numerical worker per run store. Higher priorities go first among eligible jobs, with submission order breaking ties. Up to eight earlier jobs in the same project can be prerequisites through the API or CLI. A failed or cancelled prerequisite stops its dependent study.

```bash
isophotonix queue submit experiment.isophotonix.json --study field-1 --priority normal
isophotonix queue status
isophotonix queue cancel JOB_ID
```

Use a running local Studio and pass `--port` to select its loopback port. Repeat `--after JOB_ID` to specify more than one prerequisite. The API accepts the project document at `POST /api/projects/{study_id}/queue?priority=normal&after=JOB_ID`; `GET /api/queue` lists waiting and active IDs, targets and reasons. The queue compares the saved physical configuration, project digest and numerical source identity before starting the worker. Closing Studio retains explicitly queued work. A running job interrupted by shutdown or service failure remains visibly incomplete. The next Studio launch restores the waiting jobs. A Linux file lease inherited by the worker protects against a surviving worker after a service crash. Independent local stores share a private GPU worker lease within the same user runtime directory.

Launch checks use free host memory, free disk and, for GPU jobs, driver-reported free memory on a single-NVIDIA host. They reserve 20% of available memory and 10% of available disk and record the observations at admission. Per-study memory and disk values are planning allowances. External GPU clients, containers and other users can change availability independently. A change of solver implementation or failure of the explicitly selected target requires reviewing and resubmitting the study. [Measured queue restart and worker replay](verification/project-queue.json) · [NVIDIA telemetry fields](https://docs.nvidia.com/deploy/nvidia-smi/index.html).

## Periodic and slanted gratings

A schema-v9 TE or TM study binds the actual project boxes to dielectric layers and signed diffraction orders. The slanted starter converts physical depth, fill and wall angle into editable periodic bars. [Parameters, field conventions and independent measurements](PERIODIC_DIFFRACTION.md)

## Guided planar pulse propagation

Project v2 can bind a schema-12 BeamZ pulse study to two terminal strips or both ends of one continuous strip. The rest of the planar layout may contain separate polygons with holes, rings, disks and boxes. Study settings preserve the actual source and sampling planes, cladding index, aperture, frequencies via vacuum wavelength, mesh and duration. The scalar Ez model assumes the design extends uniformly in z. The run stores the native time-dependent fields, straight and device projections, timing, source snapshot and qualification masks. [Workflow and independently measured limits](BEAMZ_REFERENCE.md).

## Bilateral mode-matching studies

A project v2 schema-14 study binds contiguous physical boxes to its numerical sections from left to right. Both input directions, actual reference planes, finite transverse wall positions, retained basis, field wavelength and mesh are preserved. Unit-power complex coefficients, evanescent branches, field reconstruction and qualification masks are included in completed exports. [Editor, CLI, native comparisons and numerical limits](MODE_MATCHING.md).
