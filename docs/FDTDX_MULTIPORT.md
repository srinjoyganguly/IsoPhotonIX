# FDTDX finite-height multiport calibration

The local study has a four-port directional coupler and a three-port Y splitter.
It uses the physical polygons, materials, reference planes and optical band in
`backend/calibrated_geometry.py`, also used by the Meep measurement. These
are bounded test circuits. Editing a catalog component does not transfer a
calibration to the edited geometry.

## Run the numerical worker

Select a IsoPhotonIX FDTDX CPU or CUDA environment, or the matching interpreter
in a standalone study export. From the source checkout:

```bash
"$FDTDX_PYTHON" scripts/calibrate_fdtdx_multiport.py \
  --case coupler --device gpu --resolution 16 --output coupler-cuda
"$FDTDX_PYTHON" scripts/calibrate_fdtdx_multiport.py \
  --case splitter --device cpu --resolution 16 --output splitter-cpu
```

The run requires a fresh output directory. To continue an interrupted run,
repeat the command with `--resume`. The worker checks the geometry, solver
versions, numerical implementation, target and SHA-256 of each completed
stage before reuse. `--reference-cache DIRECTORY` can share a measured
straight-through reference between studies with identical material masks,
source and monitor grid coordinates, pulse, spectral and convergence settings,
versions and hardware. Each device input is still excited independently.
Changing mesh, PML or aperture changes the study identity. GPU requests verify
JAX's actual device on initialization and at the end of every simulation.
The local mode preparation uses the pinned CPU eigensolver.

For coordinated runs, `--device-cache DIRECTORY` shares a native device
stage only when the complete study plan, input port, solver implementation,
versions, target and host CPU architecture match. Both caches use exclusive
locks and verify the raw archive checksum before reuse. Reused stages carry
an explicit flag. The default full run computes every input independently.

The single-column program accepts `--launch-port right_upper`. Supplying
the same reference and device cache directories to this program and a full
study lets the two workers coordinate a selected input. A real concurrent
GPU check issued two negative-x port requests, performed one device solve,
and returned identical native fields to both. That fresh solve also reproduced
the corresponding earlier full-matrix launch byte-for-byte.
[Native cache coordination check](verification/v011-fdtdx-device-cache-concurrency.json).

## Choosing the Yee material grid

Fresh studies default to `yee-aligned` after the complete CPU/CUDA matrices
passed at both 12 and 16 cells/µm. Omit the material option on `--resume`
to keep the recorded grid. An explicitly different grid is rejected, as is
a changed numerical implementation. Historical exports retain their worker
source and original arguments.

A fresh public CLI run omitting the grid flag measured all three CUDA
splitter inputs. Its complex S matrix and native monitor fields matched the
earlier explicit aligned-grid run exactly. Only integrated energy samples
changed, by at most 0.000000156 of their peak. Resuming with the model
omitted preserved all six stage archive hashes and write times.
[Default and resume measurement](verification/v011-fdtdx-qualified-default.json).

`--material-model legacy-x` reproduces the original adjacent-x tangential
averaging. `--material-model yee-aligned` translates the same cell-center
permittivities to the physical Ex, Ey and Ez locations. Ex averages its four
neighboring scalar-centre samples in y/z, Ey in x/z, and Ez in x/y. At the
outer boundary the nearest value is extended. Each field computation uses
its recorded component permittivity grid and explicit model name; the two
models have independent reference caches. These are staircase models for the
specified physical polygons, without a general conformal boundary fit.

A direct, all-3D native CUDA test of the splitter's central launch at 16
cells/µm measured arm powers of 0.380738 and 0.333903 at 1.55 µm with the
legacy placement. With Yee-aligned placement the independently sampled powers
were 0.365951 and 0.365945. The simulation used no y-mirror reduction.
[Measured material comparison](verification/v011-fdtdx-yee-material-control.json).
Use `scripts/inspect_multiport_materials.py --output PORT_REPORT.json` in the
FDTDX CPU environment to compare the local mode indices separately.

The complete Yee-aligned splitter on CUDA passed the sampled checks at
16 cells/µm. All three launch ports were simulated independently. The largest
mirror-related guided-power difference across the three frequencies was
0.00000867, and the largest reciprocity difference in complex S was 0.000797.
Against Meep's signed-electric-phase result at the same resolution, the
largest guided-power difference was 0.03846 and the complex relative L2
difference was 0.15235. [CUDA splitter matrix and matched Meep comparison](verification/v011-fdtdx-yee-splitter-gpu16.json.gz).

All four corrected-grid coupler launches also passed at 16 cells/µm on CUDA.
At 1.55 µm, the first launch delivered 0.79177 guided power to the through
port and 0.07670 to the cross port. The corresponding Meep values were
0.87387 and 0.07320. Across the band, the largest difference in guided power
was 0.08211. [CUDA coupler matrix and matched Meep comparison](verification/v011-fdtdx-yee-coupler-gpu16.json.gz).

## Straight-guide phase control

A straight guide places the near and far monitors 9.5 µm apart. Moving both
planes inward by one grid cell provides two short phase increments that
resolve the direction of propagation. The modal projection and a point sample
of the native electric field independently measure each increment. At
1.55 µm and 16 cells/µm, Meep measured +0.6540 radians per cell and FDTDX
with `legacy-x` measured +0.6685. Their measured 9.5 µm phases were
+99.4040 and +101.6066 radians, respectively. The independent short spacing
accounts for the 2.2026-radian difference within 0.001 radians at this
wavelength. It does not establish agreement on a device or correct its
phases. [Measured near/far phase and sampling positions](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v011-multiport-phase-audit.json).

Repeating that control with `yee-aligned` gave +0.65375 radians per cell
and +99.37049 radians over 9.5 µm. Against the same Meep reference the
measured difference falls to −0.03350 radians at 1.55 µm and stays within
0.03683 radians across the band. [Corrected-grid phase control](verification/v011-fdtdx-yee-straight-phase.json).

An independent normal-incidence reflection test uses a material step with
indices 1 and 2. Both launch directions have a known complex electric-field
reflection at a port 1 µm from the interface. At 64 cells/µm the absolute
complex error against Fresnel theory was 0.00074 from the left and 0.00339
from the right. The projected reflection agreed with direct native Ey
subtraction within 0.000003 across both directions and both meshes.
Run `scripts/check_fdtdx_port_phase.py --output fresnel.json` in the FDTDX
CPU environment. [Signed reflected fields and analytic control](verification/v011-fdtdx-fresnel-phase.json).

Run the straight-guide phase control in each solver environment.

```bash
"$MEEP_PYTHON" scripts/verify_multiport_phase.py --solver meep --device cpu --output meep-phase
"$FDTDX_PYTHON" scripts/verify_multiport_phase.py --solver fdtdx --device gpu \
  --material-model legacy-x --output fdtdx-phase
```

## Mesh and hardware controls

The coupler's nominal 0.125 µm gap samples as 0.1667, 0.125 and 0.100 µm
at 12, 16 and 20 cells/µm. Local even/odd mode indices then imply uniform
transfer lengths of 27.66, 19.63 and 15.56 µm. At 32 cells/µm the gap
samples as 0.125 µm and the estimated transfer length is 21.12 µm.
The high-resolution MPB calculation gives 21.85 µm for the same section.
The local Tidy3D series and its distinct material sampling are recorded
alongside these results. [Measured grid gaps and local supermodes](verification/v011-fdtdx-yee-coupler-grid.json).

The independent 24-cell first-input controls measured center-wavelength
splitter arm powers of 0.378430 and 0.378427, and coupler through/cross
powers of 0.823761 and 0.052301. The maximum 16-to-24-cell guided-power
changes across the band were 0.01683 for the splitter and 0.05280 for the
coupler. Both physical-plane complex columns retain substantial mesh
sensitivity. [Measured splitter column](verification/v011-fdtdx-yee-splitter-column24.json) ·
[Measured coupler column](verification/v011-fdtdx-yee-coupler-column24.json).

At 24 cells/µm, four rail interfaces fall exactly on voxel centers within
the coupler's uniform middle section. The explicit half-open convention
produces 1,152 mirror-differing voxels, all at these exact ties. Both sampled
rail centroids shift by −0.020833 µm while retaining their 0.5 µm widths.
Closed or open inclusion restores a symmetric binary mask but changes the
widths to 0.541667 or 0.458333 µm. The recorded field data retain the
original material model. [Exact-interface audit and static diagnostic masks](verification/v011-fdtdx-coupler-boundary-ties.json).

The 12- and 16-cell CUDA splitter matrices differ by up to 0.02164 in
guided port power. The relative L2 difference in their complex physical-plane
matrices is 1.003 using the 16-cell matrix as the denominator. The two meshes
give similar center-input output powers with appreciably different phases.
[Splitter mesh comparison](verification/v011-fdtdx-yee-splitter-gpu12.json) · [CPU at 12](verification/v011-fdtdx-yee-splitter-cpu12.json.gz) · [CPU at 16](verification/v011-fdtdx-yee-splitter-cpu16.json.gz).

To verify target repeatability, pass completed studies at identical settings
to `scripts/compare_fdtdx_targets.py --cpu CPU_DIR --gpu CUDA_DIR --output checks.json`.
The comparison verifies each archived native field checksum, material grid,
source profile, time-step count, monitor-plane field discrepancy and complex
S matrix. Its acceptance limits apply to execution on different hardware at
one fixed mesh.

The complete 12-cell coupler CPU/CUDA comparison measured a maximum
complex S difference of 0.000000131 across all entries. The maximum
discrepancy across six-component monitor planes was 0.000000566 relative
to the respective CPU scale. [Matched raw-field and matrix checks](verification/v011-fdtdx-yee-coupler-cpu-cuda12.json).

The corresponding splitter had a maximum complex S difference of
0.000000104 and a maximum guided-power difference of 0.000000063. Its CPU
worker resumed after interruption, reused five verified native stages and
ran the final device launch afresh. [Matched splitter fields](verification/v011-fdtdx-yee-splitter-cpu-cuda12.json) ·
[Measured checkpoint recovery](verification/v011-fdtdx-splitter-checkpoint-resume.json).

A fresh Jupyter kernel ran the exported 12-cell CUDA splitter notebook in
743 seconds. All seven numerical archives reproduced every array byte,
including native six-component monitor fields, the source profiles, energy
samples, and all three frequency-dependent S matrices. [Executed notebook replay](verification/v011-fdtdx-yee-notebook-replay.json).

The nominal 16-cell matrices also passed the target comparison. Across all
four coupler launches, the largest absolute CPU/CUDA complex difference
was 0.000000137. For all three splitter launches it was 0.000000111. The
largest normalized native monitor-plane discrepancies were 0.000000747 and
0.000000554, respectively. [Nominal coupler CPU/CUDA checks](verification/v011-fdtdx-yee-coupler-cpu-cuda16.json) ·
[Nominal splitter CPU/CUDA checks](verification/v011-fdtdx-yee-splitter-cpu-cuda16.json).

For a separate first-input mesh control,
`scripts/measure_fdtdx_mesh_column.py --case coupler --device gpu --resolution 24 --compare BASE16 --output fresh-column`
measures a straight reference and one device launch. Its output records
`s_column[frequency, outgoing_port]` and identifies the sole incident port.
Repeat with `--resume` to reuse completed stages from the same numerical
implementation and execution target after verifying their checksums.

## What the matrix measures

The SOI-like test circuit here is a silicon core in *homogeneous cladding*,
without a separate substrate or oxide/air interface. Lengths are in µm. The
0.5 × 0.25 straight leads have a center-to-center separation of 2.5 at opposing
same-side ports. Each port window contains one guide. The FDTD cells sample the
actual outline; longitudinal tangential permittivities use the adjacent-cell
mean. Finite-grid transverse sampling can introduce a difference between
mirror-related powers, even for a mirror-symmetric scalar footprint.

For each incident port, one straight reference and one device solve use the
same source direction and canonical quasi-TE mode. Each recorded `Ex,Ey,Ez,Hx,Hy,Hz`
phasor is projected onto the frequency-specific numerical mode. Positive Ey at
the center fixes the arbitrary modal phase gauge. Incoming and outgoing
directions follow the port's side of the device. The launched port's outgoing
reference component is subtracted, and each complex outgoing amplitude is
divided by the independently measured incoming reference amplitude. The two
guide directions, ports on the same side, and split arms are distinct. Directional
and mirror symmetry are measured after these computations.

`arrays.npz` contains complex `s[frequency, outgoing_port, incoming_port]`,
`incident`, `reference_through`, `valid_column`, optical frequency and wavelength.
Each per-stage NPZ contains native monitor phasors, projected directional
amplitudes, source profiles and electromagnetic energy samples. The JSON report
gives the port order and the full shape and convergence history.

The terminal conditions measure both the total non-PML energy and change in
complex amplitudes over consecutive checkpoints. Two consecutive checkpoints
must satisfy both the 1e-4 energy-tail ratio and 0.002 amplitude-change limit.
Straight-guide power, reciprocity and the largest singular value of the
complete S matrix appear separately. The guided-mode power sum omits radiation
and unmonitored modes; a missing guided fraction alone cannot be assigned to
a particular loss mechanism. Small reflections, phase and splitting ratios are
mesh-, aperture- and boundary-sensitive. The sampled checks use a straight
reference power difference ≤0.03, complex reciprocity difference ≤0.05 and
squared maximum singular value ≤1.05; they characterize this integration
test and do not establish a general solver error bound.

The official APIs document the source and monitor used here. The study uses
the installed FDTDX 0.6.2 implementations. [ModePlaneSource](https://fdtdx.readthedocs.io/en/latest/api/fdtdx.ModePlaneSource.html) ·
[PhasorDetector](https://fdtdx.readthedocs.io/en/latest/api/fdtdx.PhasorDetector.html).
