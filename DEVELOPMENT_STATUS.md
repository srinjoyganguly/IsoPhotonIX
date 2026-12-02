# IsoPhotonIX development status

## Ring substructure calibration · 2 December 2026

Opened on clean commit `5339581` in the physical WSL2 checkout. Ubuntu sees the RTX 3080 Ti Laptop GPU, driver 621.47 and 13,787 MiB free out of 16,384 MiB at entry. No compute clients or application listeners were active. Existing registered Python workers, driver and environments are reused. Initial checkout allocation 6,370,369,536 bytes, apparent 6,190,802,893 bytes. The 93 saved run directories occupy 1,094,045,696 allocated bytes.

**Experiment declared before acquisition.** Isolate the lower half-ring and then add one straight bus at the physical 100 nm edge gap. Use both established geometries: Ansys 3.1 µm centerline radius, 400 × 180 nm silicon, air above oxide; Tidy3D 5 µm radius, 430 × 220 nm silicon, oxide above and below. Run both at 20 and 24 cells/µm on explicit NVIDIA CUDA. Register the same physical port planes on each mesh; use straight-reference complex propagation to remove tangent lead phase. Record input direction, mode orientation, normalization, wavelength-dependent complex spectra, validity masks, GPU events, synchronized stepping, compilation and total time. Compare each vendor to its own geometry. The isolated Ansys coupling target and straight-pair splitting, local Tidy3D bend eigensolutions, and vendor full-device spectra are different observables.

**Predictions declared before acquisition.** For two identical coupling regions, form the single-travelling-mode round-trip multiplier by squaring the lead-deembedded circulating half-ring transfer. Locate zero wrapped-phase crossings using only contiguous qualified bins. Apply the same convention to the bare bend. No fitted phase offset, material-index tuning, loss adjustment or selected wavelength shift. Compare predicted resonant centers with existing native full-ring centers and the respective vendor centers. Use a 1 nm center tolerance and publish signed discrepancies. Check component mesh sensitivity against 0.02 absolute power and 0.10 rad phase where both powers exceed 0.01. Treat these as engineering thresholds. Inspect return leakage, passive-power balance and the validity of neglecting backscatter before interpreting the reduced model; do not infer agreement with a proprietary isolated S-matrix from a loaded spectrum.

**First acquisition.** Protocols committed at `6dff530`; the numerical worker and material implementation used by the original jobs are pinned at `d1fec83`. At 1550 nm the initial Ansys-geometry, 20 cells/µm bus launch delivered 14.594% to the other ring leg and 85.108% down the bus. The reciprocal launch gave 14.590% cross power. Bus-driven device stepping took 32.406 CUDA-event seconds and the straight bus control 29.898 s (2,975,000 cells × 5,568 steps each). The isolated bend transmitted 98.45% on the nominal window, but its reflected amplitude moved by 0.02239 between the 80% and 100% windows, above the independently registered 0.02 criterion. The ring-driven junction return also failed its nominal time-window check. Paired twofold-duration controls and device reruns were registered while preserving the original records. The quoted bend transmission is provisional under the joint gate.

**Fine-mesh intermediate check.** Both 24-cell Lumerical-geometry launches and their independent references completed. Straight-bus transit explains 0.513 rad of the 0.527 rad physical bus-through phase change between grids at 1550 nm. The initial 24-cell bend passes all 201 joint tests. The nominal two-half model places its central line at 1544.793 nm (bare semicircles 1544.315 nm), 0.207 nm below the archived native full-ring line and 5.299 nm below the filed Ansys line. The peak interpolation gives 72.46% at the predicted line, versus 71.53% at the filed line. At the same wavelength of 1550 nm the nominal prediction is only 1.782% against 67.442%. Comparison of peak heights therefore cannot establish same-wavelength agreement. The ring-driven return on this grid also warranted the registered duration extension. Per-stage timing, final masks and final values are recorded at closure below.

### Replaying the component experiment

From the checkout root, the FDTDX worker is `~/miniconda3/envs/fdtdx-gpu/bin/python`. Preserve the original records in `datasets/ring-substructures-20261202`; pass an empty output directory for a fresh acquisition. Each device requires its same-source, same-duration straight reference. Set `JAX_PLATFORMS=cuda` for acquisition. Use one worker at a time on this 16 GiB GPU. The two independent launches are required to measure circulating self-transfer and to test mirror reciprocity.

```bash
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
worker="$HOME/miniconda3/envs/fdtdx-gpu/bin/python"
raw=datasets/ring-substructures-20261202
fresh=$(mktemp -d)
replay=$(mktemp -d)
# Example for a fresh empty destination: straight control, then bus input into the open ring.
JAX_PLATFORMS=cuda "$worker" -m scripts.curved_ring_coupler --vendor lumerical --resolution 24 --role bus-reference --launch bus --output "$fresh"
JAX_PLATFORMS=cuda "$worker" -m scripts.curved_ring_coupler --vendor lumerical --resolution 24 --role coupler --launch bus --output "$fresh"
# Reproject existing records into new filenames. The output directory must exist.
"$worker" -m scripts.curved_ring_coupler_analysis --input "$raw" --output "$replay/curved-ring-coupler-spectrum.json"
"$worker" -m scripts.curved_ring_coupler_analysis --input "$raw" --duration-check --output "$replay/curved-ring-coupler-duration.json"
"$worker" -m scripts.isolated_ring_bend "$raw" --output "$replay/isolated-ring-bend.json"
```

Use `--vendor tidy3d` for the independent 5 µm layout and either resolution 20 or 24. For the other nominal stages run `leg-reference`, `bend` and `coupler` with `--launch leg`. The duration protocols select the reference/device pairs to rerun with `--duration-scale 2` and a separate `duration-x2` directory. Each raw receipt identifies the exact worker source, component material, native grid and device. The spectra are reduced to fundamental-mode port records; bulk field volumes were unnecessary for this measurement.

## Validated checkpoint · 2 December 2026

Baseline `8ecd616d66708f1648ddde8626545b02729bbd2e` on `feat/layout-fields-and-sketching`. The tree was clean at entry. This session delivers the first milestone A increment with a portable editable project, an engineering landing page, owned-storage controls and a real CPU/CUDA field study. Milestones B–E remain open. The previous public prerelease is v0.13.0a2. This is the sole session and milestone record.

### Entry audit

Ubuntu 24.04 under WSL2, Python 3.11.15, RTX 3080 Ti Laptop GPU, compute capability 8.6, driver 621.47, 16,384 MiB VRAM (13,870 MiB free at inspection), 30 GiB visible guest RAM. Reuse the existing Meep and FDTDX environments. Guest free space 784,115,576,832 bytes at inspection. Git contained 1,075 tracked blobs, 765,214,967 logical bytes. Historical numerical receipts are protected. No redistribution or history rewrite is authorised.

| Scope | Allocated bytes at entry | Apparent bytes at entry |
|---|---:|---:|
| Full checkout including local state | 6,444,531,712 | 6,265,858,259¹ |
| .git | 893,177,856 | 884,684,138 |
| docs/verification | 750,034,944 | 748,651,928 |
| .local (includes in-tree Meep, caches, private records) | 3,462,479,872 | 3,311,711,338 |
| .venv | 151,277,568 | 138,292,192 |
| build | 4,747,264 | 4,162,484 |
| dist | 1,581,056 | 1,570,044 |
| runs | 1,094,045,696 | 1,090,511,812 |
| frontend/dist | 67,321,856 | 67,121,659 |
| frontend/test-results | 2,043,904 | 1,970,853 |
| Shared external fdtdx-gpu environment | 6,528,086,016 | 6,444,401,554 |
| Shared user cache | 6,376,849,408 | 6,360,557,294 |
| Conda package cache | 1,018,920,960 | 928,590,628 |

¹ The first full apparent-size reading followed creation of the two small protocol files. It is a near-entry measurement.

Entry measurements used GNU du -xs -B1 and du -xs -b on each scope, plus git ls-tree -rl HEAD. Separate scope totals can overlap and count shared inodes again; guest allocation is distinct from Windows VHDX length. Installed application state directories under XDG_DATA_HOME were absent; the source service has historical in-tree state.

### Prior qualifications and open physics

The four-port coupler and three-port splitter have measured complex matrices on Meep CPU and FDTDX CPU/CUDA. The corrected Lumerical ring passed 241 numerical samples per mesh but its 24-cell central line is 1545.0 nm versus 1550.092 nm published. Drop at 1550 nm was 1.803% versus 67.442%. The Tidy3D-ring drop was 83.682% versus a digitized 2.159%. Fine Lumerical and Tidy3D grating transfers changed by 3.08 and 5.13 percentage points across grids, exceeding the two-point release criterion. Keep the rejected wall operator and all unqualified phase channels visible. Named-port layout connections and physical alignment are implemented; bend-aware routing and process-aware layout remain open. [Calibration records](docs/CALIBRATED_COMPONENTS.md) · [Circuit evidence](docs/CIRCUIT_CONNECTIONS.md).

### Gates declared at entry

- A1: create/open/save/migrate one editable finite-layout project across GUI, API, CLI and SDK. Prove execution uses the edited design. Recheck a fresh installed wheel.
- A1: audit large files, bound generated builds, expose storage inspection and implement protected cleanup. Keep historical releases and unique raw data.
- A1: predeclare an independent physical symmetry check and cross-device numerical criteria, record device, timing and uncertainty, then clean test runs.
- B: measure isolated bend and 100 nm curved coupling section phase at matched meshes before interpreting absolute ring power. Qualify generic port, material, queue and convergence features individually. C: circuit/process and inverse design. D: independent thermal/RF/semiconductor cases. E: active devices and advanced acceleration.

### Milestone evidence during implementation

Seven project tests initially passed and covered stable migrations and immutable snapshots. Four storage tests passed after correcting a test request that omitted the required solver and device. An independent clean-up test killed a worker and distinguished its disposable archive from live files, foreign files, copied marks, links and saved results. The complete pinned spatial gallery (18,336,848 bytes) was retrieved anonymously from its immutable public URL and its SHA-256 verified against the checkout. The installed compact preview takes 3,158,910 uncompressed bytes with the original spectra and selected original field samples. The complete gallery can be imported offline. No historical Git data was moved.

The first six material runs failed the predeclared 1% mirror-symmetry gate at 3.53–5.47% imbalance even though CPU/CUDA field agreement passed. Homogeneous controls passed. Explicit electric-field-grid interface averaging passed the first coarse-grid comparison. Fine meshes and standalone replays subsequently passed within the limits recorded below.

### Delivered in local 0.14.0a1

**Project and studio.** One versioned JSON document binds a shared scene, named finite-layout studies, execution settings and target. Deterministic migration covers legacy geometry and previous finite-layout configurations. GUI, FastAPI, CLI and SDK share validation. Job snapshots preserve submitted geometry, study ID, digest, arrays and the numerical implementation. The light studio includes New, Open, Recent, an admissible finite strip, explicit targets, native slice inspection, import/export, undo/redo, adjustable panes, keyboard commands and concurrent-edit detection. Specialist experiments remain accessible from the reference workspace. Documentation and release links are in the gallery. [Project architecture and public interfaces](docs/PROJECT_FILE.md) · [Studio screenshots and five browser-run receipts](frontend/evidence/studio-runs.json).

**Numerical qualification.** The experiment used an n=2 finite 3 × 0.5 × 0.5 µm strip in air, a centred Ey dipole at 1.55 µm, 0.75 µm PML and approximately 24 fs. The test integrates squared final Ey over two mirrored apertures. Acceptance was an absolute signed contrast ≤0.01 and FDTDX CPU/CUDA raw-vector relative L2 error ≤0.00005. It measures symmetry of a snapshot. No transmission coefficient follows from it. The new option averages the sampled dielectric at electric-field grid locations. Legacy configs still replay their original cell-centre scheme.

| Worker | 16 cells/µm | 24 cells/µm | Qualification |
|---|---:|---:|---|
| Meep 1.35.0 CPU | Zero observed contrast | Zero observed contrast | Both pass. A deliberate ±250 nm shift produced opposite ~1.806% contrasts. |
| FDTDX 0.6.2 CPU/CUDA | Raw-vector relative L2 0.00000251036 | 0.00000111726 | Both pass. Native inverse dielectric and axis arrays matched exactly across devices. Shifts gave +3.7732% and −3.7735% on CUDA. |
| FDTDX CUDA signed contrast | −0.00015024% | −0.00003682% | Both pass. The original six material cases remain recorded failures. |
| CUDA timing | 221,184 cells × 201 steps; 0.168573 s event, 0.172665 s synchronized, 0.689977 s compile | 746,496 × 302; 0.545099 s event, 0.557543 s synchronized, 0.68716 s compile | RTX 3080 Ti Laptop GPU, cuda:0. Events cover the stepping interval. Exclusive kernel duration was not measured. |

JAX/JAXlib and the CUDA12 plugin/PJRT were 0.10.2, CUDA runtime 12.9.79, cuDNN 9.24.0.43. The Meep worker used Python 3.11.18. Running the 18-case verifier twice reproduced every measured contrast. Standalone Python and executed Jupyter each reproduced all 10 Meep and 14 CUDA arrays byte-for-byte. The numerical receipt includes homogeneous and asymmetric controls, raw-array checksums, timing, source identity and the full run commands. An additional installed-wheel CUDA acquisition (ID 1fbd84a9bcb341d1823fda5b1f650e57) used 221,184 cells, 201 steps, 0.135358 s CUDA events, 0.138317 s synchronized, 0.700420 s compile and 9.35155 s worker total. Installed CUDA and Meep result NPZ hashes exactly matched the respective checkout 16-cell acquisitions. [Scientific receipt](docs/verification/project-field-parity.json) · [Numerical method and limits](docs/LAYOUT_FIELDS.md) · [Meep grid](https://meep.readthedocs.io/en/latest/Yee_Lattice/) · [FDTDX](https://github.com/ymahlau/fdtdx) · [JAX timing semantics](https://docs.jax.dev/en/latest/async_dispatch.html).

**Data and exports.** OS-locked, inode-marked scratch files back streamed exports. Owned leases survive active downloads, release on disconnect and can be inspected or pruned after worker termination. Archive assembly reads allowlisted regular numerical files in chunks and verifies hashes. A completed legacy Meep export preserved all 54 member digests. The core wheel offers genuine sampled gallery fields and full recorded spectra. Full reference data are optional and checked against a pinned digest. All 94 inventoried historical artifacts have distinct SHA-256 values and remain recoverable at their original tracked paths. The 25 MiB source policy explicitly accounts for the 742,204,362-byte exception set. [Dataset manifest, retrieval and size policy](docs/datasets/README.md).

**Dependencies and security.** Reused the original native environments and driver. The original pinned web dependencies returned upstream advisories for Starlette 0.49.3 and certifi 2026.6.17. The new pins are FastAPI 0.140.0, Starlette 1.10.0 and certifi 2026.11.20. Verified the three downloaded wheels against PyPI SHA-256, retained them in the existing offline wheelhouse, installed the update in the project venv and checked all 17 pinned controller packages against OSV (zero findings on 2 December). No additional numerical library or commercial licence. Hosted CI now checks this list, licence notices, Python, TypeScript, a real browser, source size, the wheel and scientific contracts. Hosted CI execution, alternate platforms, full assistive-technology review and desktop-shell qualification remain open. Starlette emits a deprecation warning for the current HTTPX test client. [Dependency notices](CREDITS.md) · [Controller checks](.github/workflows/checkpoint.yml) · [Starlette security advisories](https://github.com/encode/starlette/security/advisories) · [certifi advisory](https://github.com/advisories/GHSA-6q48-6c7w-9gw2).

### Independent review and verification

1. **Implementation review.** Verified schema migrations, duplicate IDs, bounded uploads, snapshot integrity, project-specific job history, a changed project and restore outside the checkout. Review found whole-result buffering, unexpected NPZ inclusion and symlink handling in earlier archive builders. Switched to pinned inputs and streaming hashes. Missing manifest entries now fail the size check. Bind mounts at the top of inspected state groups are skipped; active and unknown files stay protected.
2. **Physics review.** Independent neighbour enumeration, six failed legacy cases, a homogeneous control, a displaced-core reversal, both meshes and synchronized CPU/CUDA checks support the stated qualification. Corrected a float32 reciprocal reconstruction test that initially demanded exact equality against an ideal value. Native coefficients remain exactly checked. A corrected test located notebook output in its per-run directory. No ring or grating agreement gate was relaxed.
3. **Product and installation review.** Tested widths of 390, 1280, 1440 and 3840 pixels and inspected before/after screenshots. A new strip initially exceeded the mesh budget and was replaced by an admitted 3 × 0.5 × 0.35 µm model. The new GUI run measured 164,475 cells, 336 steps, 35.024 fs, peak |E| 8.332 arbitrary source units and 3.829 s solver wall time. Four migrated coupler runs produced identical arrays. The previous packager missed lazy JS/CSS. The new packager verifies the Vite manifest and includes all 12 current assets. A dependency update revealed a disconnect test with an incomplete ASGI scope. The fixed check verifies lease release on the supported protocol; the response sends bytes before releasing its descriptor.

The controller command was `.venv/bin/python -m unittest discover -s tests -v`. Final suite ran 372 tests, 340 passed and 32 requested separate native dependencies. Native follow-up is recorded in the closing accounting. The 34 focused science/project compatibility tests and 32 frontend geometry/sketch tests passed. The full project browser flow, legacy geometry with WebGL loss/recovery and legacy edit history passed. The installed browser exercised create, lazy views, persist and reopen. Preserved original [before](frontend/evidence/studio-before.png), [home](frontend/evidence/studio-projects.png), [editor](frontend/evidence/studio-design.png) and [measured field](frontend/evidence/studio-fields.png) images.

Clean offline installation and upgrade from 0.13.0a2 both passed in a disposable Python environment. The registration file was byte-identical after upgrade. Rebuilt the wheel from the sdist and compared all 163 selected runtime files and public Python modules with the checkout. Local wheel SHA-256 is `be1bd05438ea2ae29afa8d6466b1d88338a7df40cfc8b8374933fe908d113a1b`; sdist SHA-256 is `5533c8ba6edaac2d9f1266d3c3516e181838122b1081c19c1f00d56b366161d0`. Run `isophotonix web` in the project venv or install the wheel from `dist`. Additional checks included `python scripts/check_size_budget.py --verify-archives --wheel dist/isophotonix-0.14.0a1-py3-none-any.whl`, `python scripts/check_guide_links.py`, `python scripts/check_dependency_advisories.py`, `python -m compileall -q backend scripts src`, `python -m tabnanny backend src`, `pnpm run build` and `node --test geometry-model.test.mjs sketch-geometry.test.mjs`. Use the project-field receipt's reproduce command for real CPU and CUDA measurements.

### Open gates and next implementation order

| Area | Current limit | Next independently checkable step |
|---|---|---|
| A · project coverage | The unified project currently runs finite-layout field studies. Specialized modal, calibration, MPB and BeamZ studies retain their existing entry points. | Add a versioned project study for existing finite-height two-port scattering. Share one scene and two port reference planes. Test migration, malformed ports, Meep CPU and FDTDX CUDA, undo/reopen and Python/Jupyter replay of complex coefficients. |
| A · packaging and accessibility | Local browser/WSL2 wheel verified. Hosted CI, formal accessibility, native-shell/platform installers and removal of the historical Git burden remain open. | Run CI when publication is authorized. Test keyboard focus and a screen reader across the project and slice views. Move one optional historic dataset only after a second retrieval location, round-trip checksums and licence review. |
| B · calibrated components | Historical ring through/drop phase RMS errors remain 0.5745/0.6519 rad. Lumerical drop at 1550 nm was 2.652% and 1.803% at 20/24 cells/µm versus 67.442% published. Tidy3D ring and grating power/phase gates also remain open. The finite-strip symmetry result qualifies only its stated test. | Measure isolated bend propagation phase and the 100 nm curved bus–ring coupler on the same physical reference planes at two meshes. Reconstruct the ring pole and compare detuning before another expensive full ring. For each grating, hold source, etch, receiver and aperture fixed and test mesh sensitivity against the two-percentage-point bound. |
| C · layout/process/circuits | Named-port connections exist. Physical bend-aware routing, process layers, hierarchy, GDS round trips, DRC and compact-model circuit assembly require qualification. | Route one two-port connection with a declared bend radius, check path continuity and clearance, export and reimport a test cell and compare physical geometry. |
| D · multiphysics and materials | General 3D causal dispersion, loss, anisotropy and thermal/RF/carrier coupling lack independent qualification here. | First validate a passive dispersive film against a transfer-matrix or measured reference over a fixed band. Treat temperature/heating and RF as separate conservation checks. |
| E · on-chip lasers/acceleration | Passive cavity benchmarks exist. Active gain, threshold, carriers, thermal light–current curves, quantum, distributed/multi-GPU and other GPU vendors remain unqualified. | Demonstrate loaded/unloaded cavity Q and distinguish bus coupling from internal loss before fitting an active model. Benchmark any new GPU method against a trusted CPU reference. |

After correcting the optional strip starter, the final packaged Meep CPU and FDTDX NVIDIA workers again returned the exact reference arrays. Post-starter wheel CUDA acquisition eb4b0fbe4ede41fe9f1f1e6a3fe12c4f measured 0.174329 s CUDA events, 0.177855 s synchronized stepping, 0.784387 s compilation and 10.63428 s worker total at 221,184 cells × 201 steps. It ran on cuda:0. The browser check also passed against this exact build.

A separate OSV lookup of the original frontend lock found ten advisory IDs for the Vite 7.2.2 build server across 80 pinned package versions. The shipped UI is static and runs through the loopback Python service. The engineering checkpoint includes the build tool in its dependency audit.


The build now pins Vite 7.3.8 and esbuild 0.28.2. The frozen frontend install, typecheck, production build, 32 model tests and a 24.453 s real GUI acceptance run passed. The new strip and coupler again produced identical arrays. Upstream OSV returned zero advisories for all 80 final locked npm versions and 17 controller pins. The Vite MIT notice is included in the wheel. The last packaging-only change affected that notice and the wheel RECORD; all computational and GUI files were identical to the tested artifact. The finished wheel is 2,641,852 bytes (prior public 0.13.0a2 wheel 9,189,312 bytes), the sdist is 2,604,228 bytes. [Build tool releases](https://github.com/vitejs/vite/releases) · [Dependency audit](scripts/check_dependency_advisories.py).

The installed post-Vite build repeated the 16-cell strip on Meep CPU and NVIDIA, with exact saved NPZ comparisons. CUDA acquisition 0b7e1b2524f24f48a539c066b21d2fd0 measured 0.164105 s CUDA events, 0.168995 s synchronized stepping, 0.737595 s compilation and 10.11333 s worker total (221,184 cells, 201 steps, cuda:0). All three installed-build timings in this record are separate from the 25 CUDA acquisitions in the numerical receipt.

**Native test closure.** All 32 skipped controller checks passed in the existing worker environments: nine on the Meep interpreter (718.988 s, including real volumetric ports and tapers) and 23 on the FDTDX/scientific interpreter (11.498 s, repeated in 12.440 s). Together the application and workers passed all 372 distinct tests. To reproduce, capture the complete verbose unittest log and use the registered worker Python with the selector below. The FDTDX worker here supplies scientific CPU dependencies. The separate field receipt exercises actual NVIDIA hardware.

```bash
.venv/bin/python -m unittest discover -s tests -v > /tmp/isophotonix-unittests.log 2>&1
.local/meep-conda/bin/python scripts/check_native_tests.py /tmp/isophotonix-unittests.log --worker meep --controller-site "$PWD/.venv/lib/python3.11/site-packages"
~/miniconda3/envs/fdtdx-gpu/bin/python scripts/check_native_tests.py /tmp/isophotonix-unittests.log --worker fdtdx --controller-site "$PWD/.venv/lib/python3.11/site-packages"
```

### Checkpoint close and measured disk use

Baseline `8ecd616d66708f1648ddde8626545b02729bbd2e`. Commit `e5c892c` established the permanent root instructions and sole development record. Commit `a9a707249271c99d5b2b02923ca7ac2c5cf9669c` implements the tested checkpoint on `feat/layout-fields-and-sketching`. The status-only closing commit is identifiable with `git log -1 -- DEVELOPMENT_STATUS.md`. All commits are local. The public release remains v0.13.0a2.

| Scope | Allocated at entry → after cleanup (bytes) | Apparent after cleanup (bytes) |
|---|---:|---:|
| Checkout including Git and local state | 6,444,531,712 → 6,370,344,960 | 6,190,785,432 |
| Git directory | 893,177,856 → 894,148,608 | 885,342,142 |
| Historical and new scientific receipts in docs/verification | 750,034,944 → 750,080,000 | 748,694,118 |
| In-tree .local | 3,462,479,872 → 3,462,823,936 | 3,312,050,685 |
| Project .venv | 151,277,568 → 136,527,872 | 123,424,681 |
| Earlier build staging | 4,747,264 → 4,747,264 | 4,162,484 |
| Distribution artifacts | 1,581,056 → 6,246,400 | 6,235,213 |
| All 93 pre-existing saved run directories | 1,094,045,696 → 1,094,045,696 | 1,090,511,812 |
| Frontend compiled output | 67,321,856 → 1,257,472 | 1,208,655 |
| Existing frontend test-results | 2,043,904 → 2,043,904 | 1,970,853 |
| New retained screenshots and compact browser receipt | 0 → 348,160 | 335,212 |
| External FDTDX environment | 6,528,086,016 → 6,528,086,016 | 6,444,401,554 |
| Shared user cache | 6,376,849,408 → 6,376,849,408 | 6,360,557,294 |
| Conda package cache | 1,018,920,960 → 1,018,920,960 | 928,590,628 |
| Top-level legacy .local logs | 3,022,848 → 3,022,848 | 2,958,578 |

These scope measurements were taken just after the implementation commit and before saving this closing section. The checkout occupied **74,186,752 fewer allocated bytes** at that point. Three verified web-dependency wheels account for the small .local increase. Measured temporary and retired allocations include the following:

- Removed 114 superseded Vite fingerprints (71,733,248 allocated bytes, including intermediate builds), verified against the complete 12-asset Vite graph. A further patch replaced that output with another 12-asset production build.
- Removed one 581,632-byte allocated historical wheel after confirming an independent byte-identical copy and published digest. Retained the previous 0.8 and 0.9 wheels because exact alternative copies were not established. The current configuration has one verified wheel/sdist pair. Earlier ignored build staging includes 22 files without an exact matching retained wheel member; the 4,747,264-byte staging area was preserved as a unit. No historic checkout or user environment was destroyed.
- Removed 324,714,496 allocated bytes of owned scientific scratch, 16,154,624 and 6,070,272 bytes of two WSL browser QA runs, and 5,066,752 bytes of regenerated Python bytecode. The private packaging and upgrade test directory went from 184,881,152 allocated bytes (173,890,089 apparent) to zero. The released files retained 5,246,976 shared allocated bytes, leaving 179,634,176 uniquely allocated bytes removed there. Removed a 4,096-byte temporary wiring script and an empty 4,096-byte scratch directory. The enumerated WSL cleanup events total 603,963,392 bytes across the session and include newly generated temporary data.
- Windows browser QA removed 1,425,408 allocated bytes of temporary output. The isolated patched frontend staging tree was removed (98,156,544 visible allocated bytes including hard links; physical savings cannot be inferred). The existing shared pnpm cache stayed at 20,799,488 allocated bytes. Restored the reused build mirror. DrvFS reported 775,225,344 allocated and 767,252,521 apparent bytes for that shared mirror. The historical Windows 0.13.0a2 release folder remained intact.
- Guest free space measured 784,191,074,304 bytes at closing inspection. The Windows volume had 722,850,152,448 bytes free. Whole-volume free space can change independently of this checkout. No VHDX compaction, history rewrite, remote push, release or public upload occurred.

Source-size exceptions and working-copy SHA-256s passed. The principal local guide links, wheel inventory, final package notices and screenshot checksums passed. The ordinary app and temporary services were closed, the GPU had no active compute process in WSL and the owned temporary work directories were removed.
