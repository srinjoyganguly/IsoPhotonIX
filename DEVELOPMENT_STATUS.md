# IsoPhotonIX development status

## Active checkpoint · 2 December 2026

Baseline `8ecd616d66708f1648ddde8626545b02729bbd2e` on `feat/layout-fields-and-sketching`. The tree was clean at entry. This session opens milestone A with a portable editable project, an engineering landing page, owned-storage controls and a real CPU/CUDA field study. Milestones B–E remain open. The previous public prerelease is v0.13.0a2. This is the sole session and milestone record.

### Entry audit

Ubuntu 24.04 under WSL2, Python 3.11.15, RTX 3080 Ti Laptop GPU, compute capability 8.6, driver 621.47, 16,384 MiB VRAM (13,870 MiB free at inspection), 30 GiB visible guest RAM. Reuse the existing Meep and FDTDX environments. Guest free space 784,115,576,832 bytes at inspection. Git contained 1,075 tracked blobs, 765,214,967 logical bytes. Historical numerical receipts are protected. No redistribution or history rewrite is authorised.

| Scope | Allocated bytes at entry | Apparent bytes at entry |
|---|---:|---:|
| Full checkout including local state | 6,444,531,712 | pending final accounting |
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

Entry command: GNU du -xs -B1 and du -xs -b on each scope, plus git ls-tree -rl HEAD. Separate scope totals can overlap and count shared inodes again; guest allocation is distinct from Windows VHDX length. Installed application state directories under XDG_DATA_HOME were absent; the source service has historical in-tree state.

### Prior qualifications and open physics

The four-port coupler and three-port splitter have measured complex matrices on Meep CPU and FDTDX CPU/CUDA. The corrected Lumerical ring passed 241 numerical samples per mesh but its 24-cell central line is 1545.0 nm versus 1550.092 nm published. Drop at 1550 nm was 1.803% versus 67.442%. The Tidy3D-ring drop was 83.682% versus a digitized 2.159%. Fine Lumerical and Tidy3D grating transfers changed by 3.08 and 5.13 percentage points across grids, exceeding the two-point release criterion. Keep the rejected wall operator and all unqualified phase channels visible. Named-port layout connections and physical alignment are implemented; bend-aware routing and process-aware layout remain open. [Calibration records](docs/CALIBRATED_COMPONENTS.md) · [Circuit evidence](docs/CIRCUIT_CONNECTIONS.md).

### Checkpoint gates in progress

- A1: create/open/save/migrate one editable finite-layout project across GUI, API, CLI and SDK. Prove execution uses the edited design. Recheck a fresh installed wheel.
- A1: audit large files, bound generated builds, expose storage inspection and implement protected cleanup. Keep historical releases and unique raw data.
- A1: predeclare an independent physical symmetry check and cross-device numerical criteria, record device, timing and uncertainty, then clean test runs.
- B: measure isolated bend and 100 nm curved coupling section phase at matched meshes before interpreting absolute ring power. Qualify generic port, material, queue and convergence features individually. C: circuit/process and inverse design. D: independent thermal/RF/semiconductor cases. E: active devices and advanced acceleration.
