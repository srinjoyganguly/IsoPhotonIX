# Parameter sweeps and fabrication tolerance

In **Studies & results**, open **Parameter sweep** below the selected study. A sweep changes the physical project for each case and runs its explicitly selected local solver. Before submitting, **Preview sweep** compiles every edited geometry and reports its coordinates. Geometry and execution snapshots are retained for each case. Reopening a completed sweep preserves the original job identities.

## Independent coating design example

From a development checkout, run the following commands with NumPy installed. The scripts exercise a planar model separately from the interactive sweeps. The first writes a new file. The following two check the committed prior results before searching.

```sh
python -m scripts.coating_adjoint initial.json.gz
python -m scripts.refine_coating
python -m scripts.coating_margin
```

The example minimises mean reflected power for three lossless layers at normal incidence. A reverse pass through the complex interface reflections differentiates power with respect to thickness in µm. A separate solver matches both tangential fields at every interface and estimates the gradients by central differences. The first local optimum lost to a 13³ grid. [Refining the grid winner](verification/coating-refinement.json) beat a 25³ grid but placed a layer at the 60 nm lower bound.

[Leaving a margin](verification/coating-margin.json) of 3.5 standard deviations on each side gave thicknesses of 148.403, 72.619 and 88.684 nm. On 16 new wavelengths the mean reflected power increased from 0.07769% to 0.08380%. Under the same simulated errors, joint passes increased from 2,036 to 4,094 of 4,096 paired trials. A pass requires every thickness in [60,320] nm and no more than 2% reflectance at any of the 16 wavelengths. The errors include a shared Gaussian offset of standard deviation 3 nm and independent offsets of 2 nm. The [sampling assumptions](verification/coating-margin-protocol.json) have no measured process calibration.

## Choose the experiment

- **Cartesian grid** runs every combination of one or two axes, up to sixteen designs. Enter absolute coordinates in the displayed units. For example, select both rails of a two-port gap in **Solids to change together** and vary their y width through `0.625, 0.75` µm. A single incompatible lead fails validation before anything is queued.
- **Independent uniform tolerance trials** draws 4–32 independent realizations using the entered bounds and seed. Each pair of numbers is a lower and upper bound. Record how the range was chosen. A hypothetical uniform distribution describes a modeled population. Estimating fabricated yield requires justified process data and physical model accuracy.
- A job with an invalid mode, an unresolved wavelength or an incomplete simulation retains that status. Complex values and their physical native wavelength grid are available in the per-case exports. For signed diffraction orders, phase displays require more than 0.01 of incident normal power. For two-port spectra the underlying modal study's amplitude and settlement masks apply.

For a grating, choose reflected or transmitted power and a signed order. For a finite-height two-port study, select S11, S21, S12 or S22. **Design objective** ranks the cases by the worst wavelength in the measured band. The limiting wavelength accompanies the score. Maximize the minimum for transmission, or minimize the maximum for a bounded reflection specification. **Refine around best measured design** proposes neighboring coordinates within the original sampled bounds. Preview and submit them to start the next physical batch. The search establishes the best sampled point under the chosen objective.

The Cartesian display gives counts of measured cases meeting the threshold. Under the stated independent uniform tolerance model, the interface also gives a two-sided 95% Clopper–Pearson interval for the model's pass probability. With unresolved results, the lower end treats unresolved trials as failures and the upper end treats them as successes. A numerical or manufacturing systematic error is outside this sampling interval.

## Run from Python

```python
from pathlib import Path
from uuid import uuid4
from isophotonix.project import read_project
from isophotonix.sweeps import plan, submit, report, objective

project = read_project(Path("blazed.json"))
study = project.studies[0].id
axes = [
    {"parameter": "size.x", "objects": ["layer-1"], "values": [0.447, 0.453]},
    {"parameter": "size.x", "objects": ["layer-2"], "values": [1.395, 1.405]},
]
sampling = {"kind": "independent-uniform", "seed": 416550, "count": 32}
checked = plan(project, study, axes, sampling=sampling)
request_id = uuid4()  # Persist this ID before submitting. Reuse it for retries.
queued = submit(project, study, axes, sampling=sampling, request_id=request_id)
progress = report(request_id, order=-1)
# Once the runs finish:
analysis = objective(request_id, order=-1, threshold=0.25)
```

The local service defaults to port 8000. Pass `port=` to select another loopback port. Use `isophotonix sweep plan --help`, `queue --help`, `report --help` or `objective --help` for the equivalent CLI. The CLI accepts the axes as a JSON file and an explicit `--request-id` for queueing. A job can be cancelled individually in the normal study history. Reusing an ID with different physical settings fails.

## Replay the entire batch

Download **Export sweep Python and notebook** when all cases complete. Extract the ZIP. `python sweep.py --restore-only --output inputs` materializes the editable case projects, original source, requirements and native references. `python sweep.py --output computed` executes the cases in order using their recorded environments. The aggregate notebook runs the same cases and plots their native powers at each recorded wavelength. Use `--case 0` to select a single case. Each destination must be new. Identical source and data files are stored once in the ZIP and checked on restore.

The four-case grating replay produced bitwise-identical Python and Jupyter results. The two finite 3D gap cases both reproduced within their native pointwise physical tolerances; the largest absolute difference across the saved numerical arrays was 3.02×10⁻⁸. Every measured array and quality mask was checked. [Grating replays](verification/project-sweep-grating-replays.json) · [Finite-height gap replays](verification/project-sweep-gap-replays.json) · [Registered tolerance experiment](verification/design-tolerance-protocol.json) · [Measured tolerance results](verification/design-tolerance-results.json.gz)

## Sweep placed components

Open the [finite-gap example](../examples/parametric-gap.isophotonix.json) in Studio. Under **Studies & results → Parameter sweep**, select **Component recipes → Core width**, select both strips and enter `0.625, 0.75` µm. Preview the complete plan, then queue the two measured cases. Choose S11, S21, S12 or S22 at the recorded modal planes. The recipe retains the original object IDs, material assignments, display labels, connected ports and study bindings. Edits that would replace a bound member, overwrite a separately sketched shape or break an aligned connection are rejected during preview. Component counts accept integer coordinates only. Each exported case contains its regenerated physical solids and named ports.

This Meep comparison measured five wavelengths at both widths. The independently authored solid and component-recipe projects generated the same physical input and identical material and field volumes. Their four complex port coefficients differed by at most 5.44×10⁻⁹. [Native comparison](verification/component-recipe-native.json) · [Installed Studio results](verification/component-recipe-studio.json) · [Both complete export replays](verification/component-recipe-replays.json)

The selected grating design was independently propagated in Meep over three registered refinements. The 256-cell long acquisition missed the 0.08 rad phase tolerance at 0.09953 rad. The 384-cell acquisition took 2,207.97 s and passed all four limits. Maximum absolute order-power error was 0.0024473, maximum eligible phase error was 0.043671 rad, flux closure error was 2.30 × 10⁻⁷ and temporal power drift was 4.84 × 10⁻⁶. Independent reconstruction used the signed raw E and H fields. The resulting comparison covers the selected geometry and three registered wavelengths. [Original protocols and acquired meshes](verification/design-tolerance-results.json.gz) · [Independent E/H reconstruction](verification/periodic-independent-audit.json.gz)

## Converge a diffraction basis

In **Parameter sweep**, choose **Set up basis convergence** for a TE or TM periodic cell. Enter at least three increasing half-order values, preview and explicitly queue the chosen device. At each adjacent pair the service checks the largest absolute power change over signed reflected and transmitted propagating orders. It also checks wrapped complex phase where both samples exceed the selected power floor. Exact cutoffs, weak channels and floor crossings remain visible. Two consecutive passing comparisons are required at the highest completed level. A later failure withdraws the previous recommendation.

For the published 416 nm grating, the CPU sequence 7, 15, 31 and 63 half-orders failed its first power comparison at 0.006734, then passed at 0.000530 and 0.00005912. The final eligible phase change was 0.000738 rad. The 63-half-order signed transmitted powers differ from the nine published Tidy3D powers by at most 0.0008882. Tightening tolerances to power 10⁻¹² and phase 10⁻¹⁰ rad on the very same acquisitions produced a failed assessment. Uniform-layer complex amplitudes agree with the independent Airy calculation within 2.24 × 10⁻¹⁶. Both portable exports reran the sequence, matched all 11 native arrays per level, and independently recovered the signed-channel verdict. [Study protocol](verification/diffraction-basis-protocol.json) · [Native CPU results](verification/diffraction-basis-cpu.json) · [Installed Studio check](verification/diffraction-basis-studio.json) · [Python and notebook replays](verification/diffraction-basis-cpu-replays.json)

## Sweep finite rectangular strip modes

Select **Full-vector mode of a rectangular strip** as the starting geometry, choose a polarization family and explicitly select **MPB / CPU**. Under **Studies & results → Parameter sweep**, choose **Set up strip mesh check**, enter the resolutions in cells/µm, set your two relative tolerances, preview and queue. Each result gives the native effective index, electric mode area in µm², fraction of electric intensity near the transverse boundary and the individual mode qualification. The loaded cross-section assumes a centered, lossless rectangular core and an invariant propagation direction. [Field definitions and admission limits](STRIP_VECTOR_MODES.md)

The comparison orders meshes by resolution and uses `(coarse − fine) / fine` for both observables. It shows a signed change only if both adjacent modes qualify. Two completed passing intervals are the minimum for a positive conclusion on the sampled meshes. A missing interior level keeps its adjacent intervals unresolved. A width, height, core or cladding index, or wavelength scan reports each physical case separately. For the SDK or CLI, tolerances are fractions. The SDK accepts a saved project document and its study ID.

```python
from isophotonix.sweeps import plan

axes = [{"parameter": "resolution", "values": [48, 64, 96]}]
preview = plan(project, study, axes,
               strip_mesh_limits={"relative_neff": 0.005, "relative_area": 0.01})
```

The mesh scan of the 500 × 220 nm quasi-TM guide at 1.55 µm passed the 48→64 interval. At 64→96 the area changed **+4.3453%** and exceeded the registered 1% limit, while the index changed −0.1852% within its 0.5% limit. All three individual modes passed their field checks. Two further quasi-TE runs widened the core from 470 to 535 nm and raised the effective index from 2.39170 to 2.49303. An intentionally small 1.4 µm transverse window put 2.76–2.85% of the total electric intensity in the edge bands; those quasi-TM results retain their measurements and unqualified reasons. [Preregistered controls](verification/strip-vector-sweep-protocol.json) · [Native measurements and timings](verification/strip-vector-sweep.json)

The Studio download contains the original projects, signed complex E, D and H fields, physical coordinates, software sources, reference values and mesh limits. Extract it and run `python sweep.py --output computed` or execute `sweep.ipynb` with the registered MPB environment available to the Python controller. The resulting `strip-modes.json` preserves the measured per-case values and interval decisions. The installed desktop and mobile check exercised the queue, displayed the failed interval and downloaded the measured bundle. Both export routes reproduced every native array bitwise across all three levels and retained every qualification decision. [Installed Studio check](verification/strip-vector-sweep-studio.json) · [Python and executed notebook measurements](verification/strip-vector-sweep-replays.json)
