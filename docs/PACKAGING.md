# Install IsoPhotonIX locally

The buildable source archive includes the public project policies, CI workflow, offline tests and registered benchmark evidence. [Source distribution contents and checks](SOURCE_DISTRIBUTION.md)

## Optional Meep CUDA worker

In this development build the 2D slab and the finite-height 3D straight guide can run on one NVIDIA GPU under Linux or WSL2. The [Meep timestepping backend](https://meep.readthedocs.io/en/latest/GPU_Acceleration/) keeps simulation setup and readout on the host. Frequent frame exports can dominate the time for small domains. This option has no speed guarantee. MPB, layout studies, calibrated components and port studies keep their existing targets.

Use Python 3.11 on x86-64 with an NVIDIA driver and one visible device. The official [PyMeep 1.37 wheel](https://pypi.org/project/pymeep/1.37.0/) and MPI packages belong in a separate worker. From the source tree, if you do not already have that worker, create it once.

```bash
python3.11 -m venv .local/meep-cuda
.local/meep-cuda/bin/python -m pip install --only-binary=:all: -r requirements-meep-cuda.txt
```

For an installed application, a different data directory or a standalone export, point `MEEP_GPU_PYTHON` at the absolute path to that environment's Python before starting the application or notebook. An explicit override takes precedence over `meep_gpu_python` in the local worker registry and then the default `.local/meep-cuda/bin/python` in the data directory. Keep the original `MEEP_PYTHON` for CPU and MPB.

On **Projects**, press **/** to search all 27 templates. Pick a category to filter the list or type a solver name such as Meep. With one match, Enter selects it and focuses the project name. The drawings identify the starting geometry. A run requires a separate action. Drop one project, geometry or study JSON file up to 4 MiB onto **Open project**, or choose the file with Ctrl/⌘ O.

For 3D, choose **Starting geometry → 3D waveguide fields · Meep or FDTDX** and select **Meep · NVIDIA GPU**. Open **Studies & results**. The default example uses 128 × 64 × 64 cells. For the larger case below, choose **Edit study**, set the resolution to **20 cells/µm**, apply and check for 720 estimated steps. Choose **Run native waveguide study**. Verify the native CUDA steps in the result before using the field. Use the default Ey sheet, an integer number of cells along each axis and no point probes or modal receivers. There is a separate 3D capability check. A successful slab probe alone cannot enable this option. Grids up to 1,200,000 cells retain the 1.2 billion update budget. The larger profile below requires an explicit Meep GPU selection.

For a slab open **Reference studies & earlier tools → 2D simulation**. Select **Meep · NVIDIA GPU**. Refresh if a previous job held the GPU. The probe must actually propagate and read back a nonzero field. Every completed run records the native CUDA step and transfer counts under `meep_backend` in `metadata.json`. The device must be `cuda:0`, `backend_steps` must equal `time_steps`, and `fallback_steps` must be zero. A failed GPU request stops. The exported field snapshots use float32 even though the solver uses double precision.

### Measured 3D case

The [registered comparison](verification/meep-volume-protocol.json) uses the same PyMeep 1.37 worker with a single CPU thread or one RTX 3080 Ti Laptop GPU. Each trial starts a fresh worker. Times below are seconds in acquisition order within each target. Wall time includes start-up, initialisation, stepping, field extraction and writing compressed results. The stepping measurement includes the final synchronising read.

| Grid | Steps | CPU stepping | GPU stepping | CPU wall | GPU wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 × 64 × 64 | 576 | 8.47 / 13.13 | 0.94 / 0.96 | 12.57 / 20.64 | 4.87 / 4.99 |
| 160 × 80 × 80 | 720 | 22.52 / 20.34 | 1.64 / 1.75 | 31.28 / 25.80 | 7.13 / 8.23 |

Across both grids the six exported arrays per trial matched the corresponding first CPU run byte for byte. Python and Jupyter reproduced the larger NVIDIA run. The [measurements](verification/meep-volume.json.gz) include native device counts and separate CUDA-event timings. The peak board readings of 3,200 and 3,306 MiB include other activity. Concurrent CPU work, file compression and startup affect wall time. Two runs per device cannot establish a general speedup or grid convergence. For reproducible comparisons use a new directory with `python -m scripts.check_meep_volume DIRECTORY` from the development checkout, with the worker selected as above. This command executes both registered cases.

### Larger Meep CUDA guides

Select **Edit study → Set fine mesh · 32 cells/µm · 60 fs** on the default guide. Confirm the estimate of 256 × 128 × 128 cells and 1,152 steps. Apply settings and run. This preset changes only the mesh and duration. Keep the 8 × 4 × 4 µm starter geometry for the measured case.

For guides above 1,200,000 cells through 32 cells/µm, the limits are 4,194,304 cells, 1,152 steps, 4,831,838,208 updates and 256 × 160 × 160 per-axis maxima. They apply together. Before allocation, the Linux worker checks for a single NVIDIA device, PyMeep 1.37.0 double precision, at least 8 GiB free on that device, 8 GiB available host memory and 1 GiB free output space. The queue waits for headroom. A direct run stops if verification fails. The five-minute timeout and smaller budgets on other routes remain in force.

| Grid | Steps | CPU control wall (s) | CUDA wall (s) | CUDA stepping (s) |
| --- | ---: | ---: | ---: | ---: |
| 160 × 160 × 160 | 720 | 145.46 | 31.17 / 28.09 | 6.12 / 5.68 |
| 240 × 144 × 120 | 864 | 228.50 | 29.23 / 31.61 | 7.40 / 8.07 |
| 256 × 128 × 128 | 1,152 | 301.57 | 40.92 / 36.21 | 10.95 / 8.29 |

In these [six trials](verification/meep-large.json.gz) every GPU step ran natively with one upload and one download. Both runs on each grid matched the direct CPU result byte for byte in the six exported arrays. The vector fields, primary Ey and permittivity use float32 samples after double-precision stepping. The other three arrays are coordinates. The largest sampled increase over the initial whole-board reading was 1,078 MiB. Peak child resident memory was below 1.1 GiB. These observations apply to the tested straight guides, hardware and concurrent workload. They provide no convergence estimate.

The [test plan](verification/meep-large-protocol.json) uses separate CPU and application launch paths. CPU wall includes construction and compressed output. CUDA wall also includes the controller and worker startup. The first standalone 256 × 128 × 128 CPU control under load took 301.57 seconds and missed the five-minute target. The [repeat and Studio records](verification/meep-large-studio.json.gz) retain that failure. A repeat under lighter load took 161.36 seconds and reproduced the entire compressed array file. Studio cancelled the first large run and completed the retry in 30.73 seconds. Both the exported Python script and all six notebook code cells reproduced the reference arrays on CUDA. CPU controls run outside the interactive app. Keep CPU studies within their original limits.

To repeat in a checkout with the pinned CUDA worker in `.local/meep-cuda`, start from the controller environment with CUDA visible. Use one available CPU in place of 5 and a new results directory. The cube needs the earlier native double-precision control. Preserve the receipts, board samples and source archives with the data.

```bash
set -e
results=datasets/guide-study
mkdir -p datasets
mkdir "$results"
worker=.local/meep-cuda/bin/python
if [ ! -d datasets/native-volume/scale/cpu ]; then
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 taskset -c 5 "$worker" -B -m scripts.check_meep_scale cpu
fi
for name in cube long starter; do
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 taskset -c 5 "$worker" -B -m scripts.large_guide_reference "$name" "$results/$name-cpu"
done
python -m scripts.check_large_guides "$results"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 taskset -c 5 "$worker" -B -m scripts.large_guide_reference starter "$results/starter-recheck"
```

For a checkout with a built interface and workers under its own `.local`, run these commands from the checkout with the application environment active.

```bash
PYTHONPATH=src python -m isophotonix doctor --data-dir "$PWD"
PYTHONPATH=src python -m isophotonix web --data-dir "$PWD"
```

`isophotonix setup meep` installs the CPU and MPB environment. For NVIDIA, use the separate worker above. The doctor reports separate readiness and CUDA step counts for the slab and the 3D guide. Use `doctor --json` to inspect its counters. For the saved simulation use its own `metadata.json`. The `performance` record includes elapsed stepping time with frame transfers and callbacks. Its CUDA event interval includes any idle time between launches. Exclusive kernel time is unavailable.

### Two higher resolutions on the unchanged starter

For a local mesh study of the same guide, select **Meep · NVIDIA GPU**, then **Edit study**. Choose **36** or **40 cells/µm**. These two presets require the original 8 × 4 × 4 µm geometry, materials and default Ey sheet, wavelength 1.55 µm, PML 0.75 µm and duration 60 fs. The buttons change only resolution and duration. Verify the grid, reserves and target before applying settings. The worker now repeats the queue minima immediately before allocation under the GPU lock, including in new detached exports. Earlier exports retain their original worker.

| Cells/µm | Grid and cells | Steps | Required free MiB (GPU / RAM / disk) | Two CLI runs (s) |
| ---: | --- | ---: | ---: | ---: |
| 36 | 288 × 144 × 144 · 5,971,968 | 1,296 | 8,570 / 8,192 / 1,024 | 48.49 / 45.97 |
| 40 | 320 × 160 × 160 · 8,192,000 | 1,440 | 11,280 / 10,320 / 1,112 | 59.84 / 64.61 |

In [standalone controls](verification/meep-dense-standalone.json.gz), the three electric and three magnetic components, permittivity and three axes agreed byte for byte between CPU and CUDA. The [four application runs](verification/meep-dense-application.json.gz) reproduced all six exported arrays exactly against CPU after the documented storage conversion. Each used one upload and one download, with zero fallback steps. The largest sampled increase in whole-board memory was 1,910 MiB. The peak child resident size was 1,752,924 KiB. These are observations on one RTX 3080 Ti Laptop GPU. Reserve checks remain deliberately higher. Other machines or loads can still time out.

[Studio on the installed wheel](verification/meep-dense-studio.json.gz) cancelled a running 40 cells/µm job. Both field and reproduction requests for the cancelled job returned HTTP 409. A fresh run completed in 62.26 s. Its detached Python and notebook replays each made a new CUDA acquisition and returned the same arrays.

The [registered mesh check](verification/meep-dense-protocol.json) compares the signed final Ey trace on the guide centreline at 101 points from x = 0 to 2.5 µm. Across all pairs of 32, 36 and 40 cells/µm the largest relative L2 change was 2.20% and the largest relative mean-square change was 1.26%, both within 5%. The mean square describes an instantaneous field. Optical power, phase and other devices require separate convergence checks. The offline CPU controls took 562.16 and 669.79 seconds including checkpoints. Their timing protocol differs from the CLI runs.

After both meshes complete, open [Compare meshes · Ey profiles](3D_SIMULATION.md#compare-the-guide-on-two-meshes) to inspect the signed difference and export the trace with its run identities.

### Extra side clearance on the NVIDIA guide

Choose **3D waveguide fields · Meep or FDTDX**, then **Meep · NVIDIA GPU**. Set **Simulation width (y) → 4.5 µm · Extra side clearance** before creating the project. This adds 0.25 µm between the core and each lateral absorber. It widens the substrate with the domain. Core, launch and material indices stay fixed. In **Studies & results → Edit study**, choose 36 or 40 cells/µm and check the displayed memory reserves. Save and run each mesh separately, then compare signed Ey profiles. The wider guide at 32 cells/µm exceeds the general cell limit and has no exception.

| Cells/µm | Grid and cells | Steps | Required free MiB (GPU / RAM / disk) | Two CLI runs (s) |
| ---: | --- | ---: | ---: | ---: |
| 36 | 288 × 162 × 144 · 6,718,464 | 1,296 | 9,482 / 8,522 / 1,024 | 46.68 / 44.92 |
| 40 | 320 × 180 × 160 · 9,216,000 | 1,440 | 12,530 / 11,570 / 1,250 | 63.75 / 60.76 |

These two exceptions apply to the same 60 fs settings as above. The queue and native worker enforce the reserves, including during replay. A free-memory check cannot guarantee that capacity will remain available. The [four CLI trials and installed package](verification/meep-buffer-product.json.gz) reproduced CPU fields after the storage conversion. At 40 cells/µm, Studio cancelled a propagating job, refused its volume and export (409), and completed a new job in 64.19 s. The X, Y and Z sections matched saved array values and coordinates exactly. Detached Python and notebook runs completed in 75.89 and 87.56 s including replay overhead. Peak sampled board increase across these workflows was 2,089 MiB. All seven completed application acquisitions used CUDA throughout.

On the wider guide the signed 36-to-40 centreline change was 0.765% in relative L2. At x = 1, 1.5 and 2 µm, the three transverse changes were 3.883%, 3.849% and 3.852%. These tests cover one guide on one machine. The ordinary limit for the supported Meep CUDA sheet remains 4,194,304 cells. The [native comparison](verification/meep-buffer.json.gz) also checks changing the side clearance at fixed resolution.

### One 17,997,824-cell snapshot in Studio

Open the original 8 × 4 × 4 µm guide, choose the plain Meep NVIDIA Ey sheet and select **Edit study → 52 cells/µm**. Keep the 1.55 µm wavelength, 0.75 µm PML and both material boxes unchanged. Check that the estimate reads 416 × 208 × 208 and 1,872 steps, then apply and run. The preset stores 18 / 0.299792458 fs, about 60.041537 fs. Typing 60 fs would stop one step early, so validation rejects it. The 4.5 µm version still stops at 40 cells/µm. The general CUDA limit remains 4,194,304 cells.

Keep 22,290 MiB of host RAM, 11,520 MiB on the single NVIDIA GPU and 4,096 MiB of disk free. The queue checks available memory before launch. The worker repeats the checks under the GPU lock, including on exported runs. The [predeclared plan](verification/meep-52-studio.md) sets a 4,096 MiB measured ceiling on the board increase for this exact configuration. The device budget reserves twice that plus 1,024 MiB for the runtime, inside 80% of free memory. The host budget retains 1,024 bytes per cell plus 256 MiB inside the same fraction. There is no CPU fallback.

| Route | Elapsed (s) | CUDA events (s) | Peak increase on board (MiB) | Child high water (KiB) |
| --- | ---: | ---: | ---: | ---: |
| CLI 1 | 100.57 | 38.77 | 3,078 | 3,552,992 |
| CLI 2 | 99.73 | 38.11 | 3,180 | 3,568,728 |
| Installed Studio | 185.86 | 46.51 | 3,093 | 3,552,904 |
| Exported Python | 121.36 | 39.79 | 3,133 | 3,570,264 |
| Exported notebook | 132.60 | 36.95 | 2,992 | 3,570,512 |

The Studio interval includes launching the private service, cancelling a live run, verifying that its incomplete results were inaccessible, running again and inspecting and exporting the result. The completed job took 110.376 s. CUDA events cover propagation only. The board readings include other display activity. Child high water is a maximum over individual processes, including preceding trials in the same driver. These durations do not measure speedup.

The [installed and replay records](verification/meep-52-studio.json.gz) show distinct native CUDA runs with all 1,872 steps, one upload and one download each. Every saved Ex, Ey, Ez and permittivity value agreed with the native CPU controls after conversion to float32. The field coordinates and signed Ey sections also matched. The earlier [mesh controls](verification/meep-52.json.gz) document the remaining discretisation changes. Agreement on this double-precision Meep 1.37 build and RTX 3080 Ti Laptop GPU establishes a reproducible snapshot on this host. Test other systems independently.

To repeat in a prepared checkout, keep the pinned double-precision CUDA worker and both original CPU controls. Use the same shared absolute GPU lock, the verified local wheel installed in the private staging directory, Playwright with headless Chromium and the local notebook interpreter. From the repository root use new directories below `datasets` and supply the local build receipt as `$build`. Run the following commands one at a time.

```bash
python -m scripts.review_studio52 datasets/new-cli datasets/new-cli.json.gz --launch
python -m scripts.run_studio52 studio datasets/new-studio --build "$build"
python -m scripts.run_studio52 python datasets/new-studio
python -m scripts.run_studio52 notebook datasets/new-studio
python -m scripts.review_studio52 datasets/new-cli datasets/new-review.json.gz --studio datasets/new-studio
```

### Larger offline CUDA controls

We kept the guide unchanged and stopped at 18 µm/c (60.041537 fs) to match the 40 cells/µm fields. At 44 and 48 cells/µm requesting 60 fs would stop one step early. The [fixed protocol](verification/meep-fine-protocol.json) therefore uses a step count.

| Cells/µm | Grid and cells | CUDA steps | CUDA events / solver record (s) | Peak board increase (MiB) | CPU elapsed with checkpoints (s) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 44 | 352 × 176 × 176 · 10,903,552 | 1,584 | 21.85 / 61.26 | 2,260 | 899.43 |
| 48 | 384 × 192 × 192 · 14,155,776 | 1,728 | 30.77 / 88.11 | 2,453 | 1,432.64 |
| 52 | 416 × 208 × 208 · 17,997,824 | 1,872 | 36.63 / 85.09 | 3,182 | 795.53 |

[The 44 and 48 cells/µm runs](verification/meep-fine.json.gz) match CPU byte for byte on all six fields, permittivity and three axes. Each used a single upload and download, with no fallback. Across 12 signed Ey profiles (all three pairs of 40, 44 and 48, four lines each) the largest relative L2 change was 3.362% and the largest relative mean-square change was 3.879%. The external CUDA processes took 65.47 and 92.84 s including startup. CPU and GPU elapsed times cover different checkpoint workloads. These offline measurements do not qualify either mesh for application jobs, which have additional memory reserves and replay requirements.

The [52 cells/µm extension](verification/meep-52-protocol.json) kept the same clock. [All ten arrays](verification/meep-52.json.gz) matched both CPU references exactly. The 12 additional signed profiles against 40, 44 and 48 passed. The largest L2 and mean-square changes were 3.005% and 4.678%, both at x = 2 µm against 40. GPU peak host RSS was 3,314,576 KiB. The shorter wall time than at 48 is one observation under different concurrent loads. It does not demonstrate scaling. To repeat with the same local Meep build, use `python -m scripts.fine52 cpu` with CUDA hidden, then `python -m scripts.fine52 gpu` with CUDA enabled and `python -m scripts.fine52 review --output fresh.gz`. Each acquisition needs one CPU core, the verified earlier mesh records and the original checkout environment. The [separate Studio qualification](#one-17997824-cell-snapshot-in-studio) covers only the fixed 52 cells/µm snapshot.

The [side clearance control](verification/meep-buffer-protocol.json) widened the domain to 4.5 µm. [Native arrays](verification/meep-buffer.json.gz) again agreed exactly at 36 and 40 cells/µm (6,718,464 and 9,216,000 cells). That initial 44 cells/µm control used CPU only. The [following offline tests](verification/buffer01.json.gz) matched all ten CPU and CUDA arrays at 44, 48 and 52. Wider Studio presets still stop at 40. Across all 12 matched-width mesh comparisons the largest trace and mean-square changes were 3.883% and 3.879%. At fixed mesh, changing width altered the traces by at most 1.12 × 10⁻⁷ in relative L2. Reproduction of these research controls requires the Git checkout and the original double-precision CUDA build.

### Inspect a section

In **Design → 3D view**, choose **Section**. The axis selects the coordinate held fixed. For example, X gives a YZ section. Drag the slider, use the arrow keys or enter an offset in µm from the domain centre. **Through selection** moves the plane to the midpoint of the selected object's world bounds along this axis, including rotated and off-centre polygons. **Centre** restores zero. **Flip side** changes the retained half. The inequality beside the coordinate identifies the visible side.

The area in µm² belongs to the selected visible solid's cut face. It includes all disconnected pieces and excludes holes. For the ring template, the plane X = 0 cuts two 0.50 × 0.22 µm rectangles for a total of 0.22 µm². The plane Z = 0 cuts an annulus. The viewer uses the displayed triangle mesh, so its area differs slightly from the analytic value for a circle. Coincidence with an outer face gives no new cut. Overlapping objects remain separate.

**Measure** selects visible exterior surfaces and cut faces, including by keyboard. Moving the section clears earlier picks. Port arrows are hidden during sectioning. Disabling **Section** restores the full view with the same saved visibility. These controls leave the geometry, exports and solver inputs unchanged.

## Earlier packaged versions

The **IsoPhotonIX 0.13.0a2 wheel** contains the local service, the compiled React interface,
27 component families, solver adapters, examples and dependency notices. The
wheel installs the pinned application dependencies through pip. The tested
platform is Python 3.11 on Linux x86-64 under WSL2. Native solvers run in
separate environments. Tagged wheels are distributed through [GitHub Releases](https://github.com/srinjoyganguly/IsoPhotonIX/releases).

The v0.13.0a1 prerelease includes the [circuit connection editor](CIRCUIT_CONNECTIONS.md), matched GPU ring and grating measurements, [phase comparisons](COMPLEX_PORT_COMPARISONS.md) and [per-stage GPU costs](GPU_TIMING.md). The wheel contains the local interface and verified configuration choices. The larger result archives include the actual fields, recorded numerical source, editable Python program and notebook. Each design has its own commercial accuracy and mesh-convergence limits. [Measured checklist](CALIBRATED_COMPONENTS.md).

A clean offline installation of v0.13.0a1 reproduced the Meep field arrays and all 27 stored complex coefficients of the CUDA splitter. Its corrected mirror-grating replay reproduced the five stored guided powers. The source archive rebuilt all 160 wheel entries byte-for-byte. [Download the wheel and studies](https://github.com/srinjoyganguly/IsoPhotonIX/releases/tag/v0.13.0a1) · [Clean-install measurements](verification/v014-wheel-install.json) · [Download hashes and signed-out verification](verification/v014-release.json).

The largest corrected ring and grating configurations use memory profiles measured on the RTX 3080 Ti Laptop GPU. A fresh stage verifies the selected device and available memory before allocation. Other hardware needs its own measured profile for those configurations. The general CPU and NVIDIA worker setup is separate from this model-specific admission step. [Ring memory admission](RECIPROCAL_RING_STABILITY.md) · [Grating admission](GRATING_ETCH_REFINEMENT.md).

The [v0.12.0a1 release](https://github.com/srinjoyganguly/IsoPhotonIX/releases/tag/v0.12.0a1) includes the application wheel, its source archive and five measured programs independently rerun from Python and Jupyter. Use the wheel for installation. The example ZIP contains the exact inputs and reference data for the 3D ring, compact grating, 3D polygon elbow, planar TM joint and planar polygon elbow. [Download the five programs](https://github.com/srinjoyganguly/IsoPhotonIX/releases/download/v0.12.0a1/calibration-examples-v0.12.0a1.zip) · [Example verification](verification/v012-example-exports.json.gz).

The v0.12.0a2 accuracy update includes the measured ring dispersion and direct-grating result programs, plus both complete 21-wavelength Lumerical grating programs and their raw arrays. The 21-point scans require the captured local FDTDX CUDA environment. [Download v0.12.0a2](https://github.com/srinjoyganguly/IsoPhotonIX/releases/tag/v0.12.0a2) · [Measured results and limitations](POWER_MISMATCH.md).

The two larger 14-cell archives contain the original local full-geometry programs, native reference/device fields and published comparison inputs. The [curved Lumerical grating export](https://github.com/srinjoyganguly/IsoPhotonIX/releases/download/v0.12.0a1/grating-lumerical-3d-gpu-r14-v0.12.0a1.zip) uses the tilted fiber; the [Tidy3D uniform grating export](https://github.com/srinjoyganguly/IsoPhotonIX/releases/download/v0.12.0a1/grating-tidy3d-3d-gpu-r14-v0.12.0a1.zip) uses the incident Gaussian and finite taper. [Archive and numerical checks](verification/v012-vendor-grating-exports.json).

The [v0.11.0a3 release](https://github.com/srinjoyganguly/IsoPhotonIX/releases/tag/v0.11.0a3) includes the wheel, source and twelve runnable example exports. The [calibration checklist](CALIBRATED_COMPONENTS.md) tracks measured results and remaining work. [Clean install and CPU/CUDA runs](verification/v011-a3-wheel-install.json) · [Signed-out download checks](verification/v011-a3-release.json). The [v0.10 verification summary](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v010-checks.json) records the preceding preview. The [v0.9 wheel check](verification/v09-wheel-install.json) records a fresh
offline installation, an installed CLI run of the Lumerical comparison, and
real simulations of the photonic-crystal line-defect layout on CPU and NVIDIA.
The installed NVIDIA field bytes and material digest matched the corresponding
recorded family case.

The release was rebuilt from the source distribution, installed into a fresh offline Python environment with registered native workers, and checked against its public download hashes. [Installed CPU and GPU runs](verification/v012-wheel-install.json) · [Signed-out release and source hashes](verification/v012-release.json).

The [v0.12.0a2 clean-install receipt](verification/v013-wheel-install.json) verifies the installed interface, solver workers, model-specific program exports and measured CUDA powers. The [public release receipt](verification/v013-release.json) identifies the verified tag commit, wheel, source distribution, four result program archives, two standalone numerical archives and their hashes.

## Install and launch

Install the release wheel into a fresh Python 3.11 environment. To verify an offline copy, download the wheel and checksum list from the same release. [IsoPhotonIX v0.13.0a2 downloads](https://github.com/srinjoyganguly/IsoPhotonIX/releases/tag/v0.13.0a2).

```bash
python3.11 -m venv .venv-isophotonix
source .venv-isophotonix/bin/activate
python -m pip install https://github.com/srinjoyganguly/IsoPhotonIX/releases/download/v0.13.0a2/isophotonix-0.13.0a2-py3-none-any.whl
isophotonix doctor
isophotonix web
```

Choose the native solvers you want for this machine:

```bash
isophotonix setup meep
isophotonix setup fdtdx-cpu
isophotonix setup fdtdx-cuda12
isophotonix setup beamz-cpu
```

Meep setup includes MPB. The CUDA12 setup checks the actual NVIDIA target
and also verifies CPU execution. A separate CPU profile is optional. See
[managed FDTDX installation](FDTDX_MANAGED_SETUP.md) for offline wheelhouses
and the runtime selection order. The [BeamZ reference guide](BEAMZ_REFERENCE.md) describes its scoped CPU/CUDA benchmarks and the tested managed CPU profile.

Open `http://127.0.0.1:8000` in a browser. `web --port 8010` selects another
loopback port. Node and the source checkout are build-time tools. Installed
runs, registry and caches for a new installation live under
`$XDG_DATA_HOME/isophotonix` (default `~/.local/share/isophotonix`). Use
`--data-dir /path/to/state` or set `ISOPHOTONIX_DATA_DIR` to select a different
store. A second installed server can use a separate store and port.

### Upgrading from Photonics Workbench

IsoPhotonIX is a new Python distribution. A fresh virtual environment is the simplest upgrade. To reuse the same Python environment, **uninstall the old distribution first, then install the new wheel**. Both distributions own the compatibility launcher and import shim. Removing the old distribution after installing IsoPhotonIX can remove those shared files. With the existing virtual environment active, run these commands in order.

```bash
python -m pip uninstall photonics-workbench
python -m pip install https://github.com/srinjoyganguly/IsoPhotonIX/releases/download/v0.13.0a2/isophotonix-0.13.0a2-py3-none-any.whl
isophotonix doctor
```

User data and managed solver environments live outside the pip installation. The new command is `isophotonix` and the Python import is `isophotonix`. Existing scripts can also use the earlier `photonics-workbench` command and `photonics_workbench` import.

On first launch, the new default store takes precedence if it exists. Otherwise IsoPhotonIX reuses the previous `$XDG_DATA_HOME/photonics-workbench` directory when present, including its saved runs and worker registrations. You can select the old store explicitly if both exist. The precedence for overrides is `--data-dir`, then `ISOPHOTONIX_DATA_DIR`, then `PHOTONICS_DATA_DIR`. Keep using the same browser origin to reopen saved editor drafts.

The v0.13.0a1 and earlier study downloads keep their original asset names, numerical source and checksums. The v0.13.0a1 release contains the original measured GPU programs. [Historical study archives](https://github.com/srinjoyganguly/IsoPhotonIX/releases/tag/v0.13.0a1).

The tested upgrade reopened a completed 3D study from v0.13.0a1 with identical field data and the same registered solver locations. The new source archive also rebuilt the published wheel byte-for-byte. [Upgrade, clean-install and public download checks](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/isophotonix-rename.json).

## Run or export a calibrated preset

Open **Calibrated components** in the web or desktop interface. New FDTDX studies use electric-field-aligned permittivity by default. The original grid remains selectable, and imported revision-1 configurations retain their original numerical defaults. New ring and grating commands default to one bounded measurement; choose the full scope explicitly to run the full sensitivity campaign. Select an execution target. **Export Python + notebook** saves the preset before simulation. After a successful local run, the result export includes its measured arrays and a reference manifest. Both Python and Jupyter execute the captured numerical source in the chosen worker.

The installed command uses the same code:

```bash
isophotonix calibrate multimode --solver meep --device cpu --resolution 48 --offset-um 0.125 --output joint-results
isophotonix calibrate splitter --solver fdtdx --device gpu --material-model yee-aligned --export-only --output splitter-program
isophotonix calibrate grating --solver meep --device cpu --grating-scope tidy3d-compact --resolution 40 --output beam-results
```

The first command creates a report, raw numerical samples and `python-notebook-results.zip`. The second creates `python-notebook.zip` for execution on a CUDA machine. The third measures the published grating geometry with the compact beam aperture. Use `calibrate ring --solver meep --device cpu --ring-scope lumerical --output ring-results` for one loaded-ring spectrum. In the extracted directory, run `python run.py --output new-result` or open `calibration.ipynb`. For a ring or grating spectrum, click the curve or choose a measured wavelength to read its power fraction. Wavelengths excluded by the numerical checks are marked unqualified. A replay of a result export checks its numerical arrays and recorded observables. For long calculations, pass `--checkpoint PATH` to the installed calibrate command or exported run.py. Choose a fresh result directory on retry. The worker checks the saved stages and the numerical source before reuse. For interrupted calibrated jobs started in the GUI, select the original run and choose **Resume saved study** to continue its captured program. Solvers, sources, materials, mesh and wavelength samples are specified in each export. [Per-preset verification](CALIBRATED_COMPONENTS.md).

## Full spatial calibration studies

Open **Calibrated components** and select **3D bus-loaded ring** or **3D finite-width grating**. Choose a physical geometry and select **FDTDX · GPU**. A passing run records the detected NVIDIA device, normalized spectra and native field coordinates. Runs can take considerably longer than a compact grating on the same device. Click a ring or grating field, or use the arrow keys, to inspect individual numerical samples.

```bash
isophotonix calibrate ring-3d --solver fdtdx --device gpu --geometry-3d lumerical --resolution 16 --duration-um-c 3200 --output loaded-ring
isophotonix calibrate grating-3d --solver fdtdx --device gpu --geometry-3d compact --resolution 12 --output finite-grating
isophotonix calibrate multimode-tm --solver meep --device cpu --port-distance-um 1.25 --output tm-joint
isophotonix calibrate layout-ports-2d --solver meep --device cpu --resolution 32 --output planar-elbow
isophotonix calibrate layout-ports-3d --solver fdtdx --device gpu --resolution 16 --output finite-elbow
```

For either layout-port study, open **Edit polygons and ports** to inspect or change the layout document. The installed command accepts the same file with `--layout PATH`. Use `--export-only` to get the exact study program and notebook before a solver run, or take the measured bundle from a completed run. The original planar ring and grating programs remain available as `ring` and `grating`. [Bus-loaded ring model and numerical checks](LOADED_RING_3D.md) · [Finite-width grating model](FINITE_GRATING_3D.md).

### Compare material and geometry sampling

Select **3D bus-loaded ring** and choose **Ring boundary sampling**, or select **3D finite-width grating** and the **Lumerical curved grating and fiber** geometry to choose its material sampling. The existing baseline remains the default. The 12-cell Lumerical grating can also acquire 21 wavelength samples between 1500 and 1600 nm. Each source program records its selected interface model and spectral grid.

```bash
isophotonix calibrate ring-3d --solver fdtdx --device gpu --geometry-3d lumerical --resolution 16 --ring-interface exact-area --output ring-area
isophotonix calibrate ring-3d --solver fdtdx --device gpu --geometry-3d lumerical --resolution 16 --ring-interface exact-area --ring-material palik-ade --output ring-dispersion
isophotonix calibrate grating-3d --solver fdtdx --device gpu --geometry-3d lumerical --resolution 14 --grating-material-model direct-yee --output curved-grating
isophotonix calibrate grating-3d --solver fdtdx --device gpu --geometry-3d lumerical --resolution 12 --grating-material-model direct-yee --grating-spectrum dense --output grating-spectrum
```

Use a fresh output directory for each run or add `--export-only` to get the local Python and notebook programs without starting a solve. The denser measurement uses additional detector memory and checks the free memory on the selected NVIDIA device before acquisition. [Correction experiments, reference planes and accuracy gates](POWER_MISMATCH.md).

## Set up the numerical runtimes

For the supported managed Meep/MPB profile, install Conda and run:

```bash
isophotonix setup meep --conda /path/to/conda
isophotonix doctor --json
```

`setup meep --offline` uses the Conda cache and the bundled Linux x86-64 lock.
The installer checks package identities, runs a Meep field calculation and an
MPB mode check, then registers the working interpreter. It can reuse a
previously qualified managed prefix. To use existing environments instead,
set `MEEP_PYTHON` and/or `FDTDX_PYTHON` to their Python executables. Follow the
[FDTDX CPU and NVIDIA environment instructions](SETUP.md) to prepare FDTDX.
The doctor command probes each execution target and reports its availability.

To reproduce a saved study through the installed CLI:

```bash
isophotonix run config.json --output reproduced-run
```

The output directory must be new. Saved-run Python/notebook exports also
contain their numerical source and can be replayed independently. [Standalone
exports](REPRODUCIBLE_EXPORTS.md).

The [v0.8 baseline verification](verification/v08-checks.json) records the
tested artifact's SHA-256. A fresh offline installation provisioned all 90
locked Conda packages and checked the expected MPB homogeneous-mode frequency
of 0.125. Repeating setup reused the same interpreter. The installed CLI
reproduced the GUI taper arrays with managed Meep and with the existing
NVIDIA FDTDX environment. [Managed profile record](verification/v08-managed-install.json).
The installed browser also completed the real taper journey, including
field and material inspection and export. [Browser record](verification/v08-wheel-browser.json).

## Build the wheel from source

First build `frontend/dist` with the pinned package manager as described in
[SETUP.md](SETUP.md). From the repository root, run:

```bash
python3.11 -m pip wheel --no-deps . --wheel-dir dist
```

For an offline build, use an environment with the declared setuptools build
requirement and add `--no-build-isolation --no-index`. The build selects the
script and stylesheet referenced by the compiled index, along with the listed
application modules, examples, measured public benchmark, environment locks
and redistributable notices. The installed service keeps writable state separate
from these resources. [PyPA packaging guide](https://packaging.python.org/en/latest/tutorials/packaging-projects/),
[setuptools package data](https://setuptools.pypa.io/en/stable/userguide/datafiles.html).

`scripts/verify_wheel_install.py` creates a clean environment outside the
checkout, installs via local wheels, checks dependencies, runs an actual Meep
taper through the installed service, restarts it and compares fresh CLI and
standalone Python results with the saved arrays. [Verification record](verification/v08-wheel-install.json).

The installed GUI also completed a real edited taper through Meep CPU.
The browser compared all nine component/plane field views against their
numerical samples and downloaded the results and Python/notebook bundle.
[Installed GUI verification](verification/v08-wheel-browser.json).

The current preview includes managed FDTDX and BeamZ CPU profiles and a dedicated desktop browser window. The following notes retain dependency research and platform goals from the original roadmap.

## Dependency facts and current evidence

| Component | Official distribution / requirement | What is established here |
| --- | --- | --- |
| Meep | Conda-forge or PyPI `pymeep` | Conda PyMeep 1.35.0 passed the managed CPU checks. The separate PyPI 1.37.0 worker passed the [measured 3D comparison](#measured-3d-case) on CPU and NVIDIA. |
| MPB Python interface | Uses the Meep Python environment through `from meep import mpb` | The managed profile verifies a homogeneous mode in MPB 1.12.0. The public slab/strip benchmarks have separate numerical evidence |
| FDTDX | PyPI `fdtdx`, with a compatible JAX installation | FDTDX 0.6.2 / JAX 0.10.2 passed real slab simulations after fresh CPU and CUDA12 installations |
| BeamZ | PyPI `beamz`, upstream `beamzorg/beamz` | BeamZ 0.6.2 ran independent CPU and NVIDIA propagation benchmarks and a CPU slab eigenmode comparison |
| NVIDIA execution | Compatible host driver plus JAX CUDA dependencies for the JAX route | RTX 3080 Ti Laptop GPU execution verified inside WSL; this does not establish support on other hosts |

### Meep and MPB

[Meep's installation guide](https://meep.readthedocs.io/en/latest/Installation/)
describes both Conda and PyPI packages. The original roadmap recorded a
404 response for PyPI. The [1.37.0 release](https://pypi.org/project/pymeep/1.37.0/)
is now available. IsoPhotonIX tested the wheel on Linux x86-64 under WSL2.
Keep the managed Conda environment for CPU and MPB. The separate CUDA worker
uses the package named `pymeep`. The [package named meep](https://pypi.org/project/meep/)
is an unrelated task runner.

Use a pinned, platform-specific Conda environment with conda-forge channel
priority and a recorded artifact lock. A managed micromamba/Conda bootstrap is
an implementation choice still to qualify; downloading it requires a pinned
upstream artifact and checksum. Detect an existing compatible installation
before downloading another. A fallback installer must be explicitly identified
in the setup report; it must not change the requested execution device.

MPB's [Python tutorial](https://mpb.readthedocs.io/en/latest/Python_Tutorial/)
imports `meep.mpb`. Probe that module and run an actual eigenproblem separately
from Meep's FDTD smoke test. Do not assume that an arbitrary distribution named
`mpb` on PyPI supplies this interface.

### FDTDX, BeamZ and JAX

The [FDTDX project](https://github.com/ymahlau/fdtdx) documents pip installation.
Direct official PyPI metadata returned FDTDX **0.6.3**, requiring Python
`>=3.11,<3.15`, on the check date. This does not supersede our verified **0.6.2**
baseline: upgrade only after the adapter regression and numerical tests pass.

The [BeamZ installation guide](https://www.beamz.tech/docs/getting-started/)
identifies `pip install beamz`. Direct official PyPI metadata returned release
**0.6.0**, Python `>=3.11,<3.15`, and wheels for Linux x86-64/aarch64, macOS
x86-64/arm64, and Windows x86-64. Those wheel tags establish artifact availability,
not working CPU/GPU execution. Use release metadata and a lock, not a moving
repository branch, to select its version. Its adapter must identify the exact
backend used and reject unavailable targets.

[JAX's installation guide](https://docs.jax.dev/en/latest/installation.html)
distinguishes CPU, Linux NVIDIA, and experimental WSL2 GPU support. Native
Windows NVIDIA JAX execution is not a supported route. NVIDIA drivers remain
a host prerequisite; pip-installed CUDA components do not install the host
driver. Current upstream guidance includes CUDA 12 and CUDA 13 routes. Keep
our verified CUDA 12 profile until a separate CUDA 13 profile has passed device
and real-solver checks. A wheel being installable or a GPU appearing in a device
list is insufficient: synchronize a small device operation, then run a solver.

## Environment and adapter architecture

Use one lightweight application environment and separately versioned worker
environments. Initial managed profiles should be:

| Profile | Contents | Isolation reason |
| --- | --- | --- |
| `meep-mpb-cpu` | Qualified PyMeep and its compatible native dependencies | Native numerical libraries and MPI/BLAS compatibility |
| `fdtdx-cpu` or `fdtdx-cuda12` | Qualified FDTDX/JAX dependency lock | Explicit CPU or CUDA installation and reproducible JAX versions |
| `beamz-cpu` or a qualified BeamZ GPU profile | Qualified BeamZ backend dependencies | Its dependency constraints and backend lifecycle evolve independently |
| App environment | API, schema, CLI, local file services; optional desktop extra | Starting and repairing the GUI should not import a broken solver |

Keep user data and projects outside the package installation directory. Use
platform-appropriate per-user data, cache and configuration paths. Store each
runtime under a lock-derived identifier and activate it only after installation,
`pip check` or equivalent, import probing, and a small real calculation succeed.
An interrupted install must not replace a working runtime.

A runtime registry should record the interpreter, platform/architecture,
dependency lock digest, installed versions, installer source, probe results,
supported studies and targets, and last verification time. Local absolute paths
stay local; exported provenance uses useful version information without leaking
personal directory names.

Each adapter implements a narrow process protocol: `probe`, `capabilities`,
`validate`, `estimate`, `run`, `cancel`, and result loading. A study and output
directory are serialized data. The application launches a fixed worker module
with explicit arguments and a controlled environment, not a user-composed shell
command. Structured events carry progress, warnings, errors, and completion.
All output is tied to an immutable study snapshot. Unsupported capabilities
must fail before a run, with the reason visible in both GUI and CLI.

Upgrade profiles side by side, then retain the previous verified profile until
the replacement is usable. Repair should leave projects and results intact.
Uninstall must distinguish application code, managed solver environments,
download caches and user projects. Removing the app should never silently
remove research data.

## Local web and desktop architecture

Run `isophotonix desktop` for the dedicated local Chromium application window on the qualified WSL2 host. The port and profile remain stable between launches. See [Desktop window](DESKTOP_WINDOW.md) for browser selection, local storage and shutdown behavior. The following design notes describe possible future native shells.

Use the same built React interface and API for both modes. The CLI starts a
loopback-only service, obtains an available port, waits for health, and opens
the browser or desktop window. On shutdown, stop only processes owned by that
application instance and preserve completed runs. Define behavior for active
jobs and a second application instance.

Prefer a **pywebview prototype** for the pip-oriented desktop milestone, subject
to testing. Its [architecture guide](https://pywebview.flowrl.com/guide/architecture.html)
supports a window pointed at a local web service. Its
[installation guide](https://pywebview.flowrl.com/guide/installation.html)
documents platform-specific web-engine requirements, including WebView2 on
Windows and Qt/GTK choices on Linux. A working browser WebGL viewport does not
guarantee the embedded engine works; test Three.js, rendering, picking, files,
downloads, keyboard shortcuts and high-DPI scaling inside the actual window.

| Desktop option | Fit for this project | Decision |
| --- | --- | --- |
| pywebview | Python launcher with an embedded web engine; close to the pip application model | Prototype first; qualify Linux/WSLg and a native Windows shell separately |
| Tauri | Native installer and window lifecycle, with a Python service sidecar | Revisit if a signed standalone installer becomes the primary distribution; adds Rust/platform build requirements |
| Electron | Bundled Chromium and a familiar web application process model | Alternative if consistent WebGL behavior outweighs the larger runtime and extra distribution stack |

These are architecture choices, not current product features. Official
[Tauri prerequisites](https://v2.tauri.app/start/prerequisites/) and
[Electron process documentation](https://www.electronjs.org/docs/latest/tutorial/process-model)
describe their additional runtime/build model.

For Windows, distinguish a native desktop window from native solver execution.
A Windows shell talking to a WSL2 service is a separate integration with startup,
path translation and process-lifecycle tests. Until qualified, the supported
Windows experience is the local browser with the service and solvers inside
WSL2. Do not advertise native Windows Meep or NVIDIA JAX merely because the
desktop window opens on Windows.

Before exposing package installation or richer file operations through the
local API, add session authentication and origin/host checks. A random per-launch
token and constrained API routes are appropriate even on loopback. pywebview's
[security guide](https://pywebview.flowrl.com/guide/security.html) explicitly
addresses local REST API CSRF protection. Solver installation is not an endpoint
that arbitrary web pages should be able to trigger.

## Distribution and notices

The project's own code is MIT licensed. Preserve separate notices for
[Meep GPL-2.0-or-later](https://meep.readthedocs.io/en/latest/License_and_Copyright/),
[MPB GPL-2.0-or-later](https://mpb.readthedocs.io/en/latest/License_and_Copyright/),
[FDTDX MIT](https://github.com/ymahlau/fdtdx/blob/main/LICENSE),
[BeamZ Apache-2.0](https://github.com/beamzorg/beamz/blob/main/LICENSE), and
[JAX Apache-2.0](https://github.com/jax-ml/jax/blob/main/LICENSE).
CUDA and desktop dependencies have their own terms and notices. A per-release
dependency inventory must describe the exact artifacts distributed. Process
isolation is an engineering choice, not a blanket conclusion about licensing.
If native solver binaries are redistributed, include their required notices and
source-availability obligations for that distribution.

Use built frontend assets as wheel package data with hashes and frontend notices.
Build wheels in a clean pipeline, inspect their contents, install into a fresh
environment, and verify startup without a repository or Node installation.
Private handoffs, contact details, raw chats, credentials, local paths and
reference screenshots remain excluded.

## Acceptance gates for a supported package

1. Core wheel installs in a fresh supported Python environment and launches the
   UI without a source checkout or Node.
2. Managed setup installs each requested profile from pinned official artifacts;
   interruption, retry, unavailable network and disk exhaustion are handled.
3. Every offered solver passes a real numerical smoke test. GPU selection is
   checked on actual arrays and never retried silently on CPU.
4. The installed app completes the GUI journey and exports a reproducible result.
5. Offline restart works after dependency installation; all simulation traffic
   remains on the machine.
6. The selected desktop web engine passes the same interactions and can close
   cleanly without abandoned worker processes.
7. Upgrades preserve projects and earlier results; repair leaves a working
   runtime available; uninstall preserves user data by default.
8. CI and release notes distinguish tested platform/profile combinations from
   experimental or unsupported ones. Linux/WSL2 x86-64 comes first; macOS and
   other platforms require their own installation and numerical evidence.

A browser interrupted a native compact-grating study after its incident reference had been recorded, then resumed the original job. The checksum and timestamp of the native reference and the captured source manifest were preserved. The resumed result measured the same central coupling as the original run. [Browser resume verification](verification/v011-browser-resume.json).

### Local physical mask checks

Install the optional rule engine with `pip install "IsoPhotonIX[drc]"`, or set `ISOPHOTONIX_DRC_PYTHON` to a local Python with gdstk 1.0.0 and KLayout 0.30.2. Open **Design → Process layers & GDS**, apply a process layer map, then open **Design-rule checks**. Enter a width and a spacing limit for each selected layer/datatype. A thickness limit uses the layer map's vertical interval. The deck is user supplied.

The checker reads the exported GDS, resolves instances in physical coordinates and merges touching edges. Lateral limits use integer multiples of the stream database unit. A dimension exactly on the threshold passes. Within-layer spacing includes holes and notches. The engine retains point contacts and can flag vertices that snap to acute angles when a rotated mask is rounded. Empty selected layers give an inconclusive result. Every violation is counted, with up to 256 edge-pair markers displayed.

The results panel can save the rule deck, native report, and a Python/Jupyter replay containing the inputs. The CLI runs a local check on a saved project.

```sh
isophotonix gds drc project.json --process process.json --rules mask-rules.json --output mask-report.json
```


### Verified local build

From the source checkout, build the frontend with its locked pnpm dependencies. Then use the project Python environment with the build requirements from pyproject.toml.

```sh
(cd frontend && pnpm install --frozen-lockfile && pnpm run build)
python scripts/build_local_release.py --output dist
```

The command compares two independent wheel and source builds, rebuilds the wheel offline from the source archive and checks the three wheel hashes. It preserves existing files with different bytes. Set SOURCE_DATE_EPOCH to a stable release timestamp for release-specific archive dates. The default epoch is 1 January 1980. The reproducibility claim applies to the same build tool versions and compiled frontend. The source archive includes the reviewed SDK, editable frontend sources, lockfile and shipped production assets. Its portable periodic tests run with `python -m unittest discover -s tests` in the extracted archive after installing its documented dependencies. The source allowlist lives in [packaging/source-files.txt](../packaging/source-files.txt).

Historical local development packages that predate deterministic builds can use `scripts/local_artifact_recovery.py` to verify reconstruction from a Git revision, matching original frontend build and a small local recovery recipe. Keep the original until the restored archive matches its full SHA-256. Public releases and user-run data have separate retention policies.
