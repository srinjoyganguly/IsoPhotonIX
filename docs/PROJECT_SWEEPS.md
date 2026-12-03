# Parameter sweeps and fabrication tolerance

In **Studies & results**, open **Parameter sweep** below the selected study. A sweep changes the physical project for each case and runs its explicitly selected local solver. Before submitting, **Preview sweep** compiles every edited geometry and reports its coordinates. Geometry and execution snapshots are retained for each case. Reopening a completed sweep preserves the original job identities.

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

The four-case grating replay produced bitwise-identical Python and Jupyter results. The two finite 3D gap cases both reproduced within their native pointwise physical tolerances; the largest absolute difference across the saved numerical arrays was 3.02×10⁻⁸. Every measured array and quality mask was checked. [Grating replays](verification/project-sweep-grating-replays.json) · [Finite-height gap replays](verification/project-sweep-gap-replays.json) · [Registered tolerance experiment](verification/design-tolerance-protocol.json) · [Measured tolerance results](verification/design-tolerance-results.json)

## Sweep placed components

Open the [finite-gap example](../examples/parametric-gap.isophotonix.json) in Studio. Under **Studies & results → Parameter sweep**, select **Component recipes → Core width**, select both strips and enter `0.625, 0.75` µm. Preview the complete plan, then queue the two measured cases. Choose S11, S21, S12 or S22 at the recorded modal planes. The recipe retains the original object IDs, material assignments, display labels, connected ports and study bindings. Edits that would replace a bound member, overwrite a separately sketched shape or break an aligned connection are rejected during preview. Component counts accept integer coordinates only. Each exported case contains its regenerated physical solids and named ports.

This Meep comparison measured five wavelengths at both widths. The independently authored solid and component-recipe projects generated the same physical input and identical material and field volumes. Their four complex port coefficients differed by at most 5.44×10⁻⁹. [Native comparison](verification/component-recipe-native.json) · [Installed Studio results](verification/component-recipe-studio.json) · [Both complete export replays](verification/component-recipe-replays.json)

The selected grating design was independently propagated in Meep over three registered refinements. The 256-cell long acquisition missed the 0.08 rad phase tolerance at 0.09953 rad. The 384-cell acquisition took 2,207.97 s and passed all four limits. Maximum absolute order-power error was 0.0024473, maximum eligible phase error was 0.043671 rad, flux closure error was 2.30 × 10⁻⁷ and temporal power drift was 4.84 × 10⁻⁶. Independent reconstruction used the signed raw E and H fields. The resulting comparison covers the selected geometry and three registered wavelengths. [Original protocols and acquired meshes](verification/design-tolerance-results.json) · [Independent E/H reconstruction](verification/periodic-independent-audit.json)

## Converge a diffraction basis

In **Parameter sweep**, choose **Set up basis convergence** for a TE or TM periodic cell. Enter at least three increasing half-order values, preview and explicitly queue the chosen device. At each adjacent pair the service checks the largest absolute power change over signed reflected and transmitted propagating orders. It also checks wrapped complex phase where both samples exceed the selected power floor. Exact cutoffs, weak channels and floor crossings remain visible. Two consecutive passing comparisons are required at the highest completed level. A later failure withdraws the previous recommendation.

For the published 416 nm grating, the CPU sequence 7, 15, 31 and 63 half-orders failed its first power comparison at 0.006734, then passed at 0.000530 and 0.00005912. The final eligible phase change was 0.000738 rad. The 63-half-order signed transmitted powers differ from the nine published Tidy3D powers by at most 0.0008882. Tightening tolerances to power 10⁻¹² and phase 10⁻¹⁰ rad on the very same acquisitions produced a failed assessment. Uniform-layer complex amplitudes agree with the independent Airy calculation within 2.24 × 10⁻¹⁶. Both portable exports reran the sequence, matched all 11 native arrays per level, and independently recovered the signed-channel verdict. [Study protocol](verification/diffraction-basis-protocol.json) · [Native CPU results](verification/diffraction-basis-cpu.json) · [Installed Studio check](verification/diffraction-basis-studio.json) · [Python and notebook replays](verification/diffraction-basis-cpu-replays.json)
