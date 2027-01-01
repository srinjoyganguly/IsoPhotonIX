# BeamZ passive reference studies

The earlier BeamZ 0.6.2 reference studies measure two quantities. A short electromagnetic
time-domain run measures the phase velocity and wave impedance of a dielectric
on an explicitly chosen CPU or NVIDIA GPU. A separate CPU eigenmode calculation
measures the fundamental TE index of a silicon slab from a published Lumerical
example. The BeamZ reference command runs locally. The editable planar pulse study below also uses BeamZ.

Open the published benchmarks in the workbench and expand **BeamZ propagation · CPU and NVIDIA** to inspect both measured phase-velocity series.

## Editable planar pulse study

In Studio create **Planar waveguide pulse and gap**, open **Studies & results**, select the local target and add the study. The design editor controls the actual dielectric solids. Each terminal must reach its outer absorber and have the same cross-section as the other terminal. Additional shapes may occupy the region between the two monitored planes. The calculation assumes constant, lossless indices and invariance along z. The two-dimensional electric field points along z.

For an offline study, create a project, run its selected study and inspect a stored field frame.

```bash
isophotonix planar-pulse example --device cpu --gap-um 0.125 -o gap.json
isophotonix run gap.json --study pulse-1 --output gap-run
isophotonix planar-pulse field gap-run --frame 2 -o snapshot.json
```

BeamZ launches the fundamental mode along +x in a matched straight guide and in the edited device. Each simulation records two integration windows, the transverse E and H phasors, native forward and backward mode amplitudes and modal fit diagnostics. The device also saves signed, time-stamped Ez snapshots and all three final staggered fields. The measured transmission includes the travel phase between the two reference planes. The reflected amplitude removes the measured backward leakage of the matched straight guide. The native amplitude planes lie half a cell beyond the electric sampling planes, toward +x. Only the left port is excited.

The 125 nm gap qualified at all three wavelengths on both 24 and 48 cells/µm. At 48 cells/µm the largest absolute power differences from independent native Meep were 0.000022 in transmission and 0.00137 in reflection. The largest transmitted phase difference was 0.00052 rad. Moving the measured reflected amplitude to the same physical reference plane reduced the largest reflected phase difference to 0.00034 rad. For the 375 nm gap, the native fundamental-mode reconstruction residual exceeded 0.20 at every wavelength on both meshes and remained above 0.20 when the receiving planes moved outward. Studio displays the estimates and failed limit, and masks their phases. A separate rotated, notched insert changed the actual dielectric cells and fields. [Measured spectra, physical reference planes and controls](verification/beamz-planar.json.gz).

The **Wide planar waveguide** Studio starters use 1.5 µm ports. The 125 nm gap and a 500 nm long index step (2.00 → 1.98 → 2.00) passed the registered CPU checks at 24 and 48 cells/µm. At 1550 nm on the finer mesh, the weak step reflected amplitude 0.007251 in BeamZ and 0.007042 in Meep. Replacing the insert with the surrounding index gave 0 in BeamZ and at most 0.000131 in Meep across the three wavelengths. Every weak reflection remained below the 0.001 power floor for displaying phase. Each project can also be generated with `isophotonix planar-pulse example --device cpu --width-um 1.5 --gap-um .5 --insert-index 1.98 -o weak-guide.json`. [Registered controls and measurements](verification/beamz-wide-weak.json)

The standalone Python program and Jupyter notebook run the same solver used by the GUI. The completed-run bundle contains native reference data, source and software versions. Set BEAMZ_PYTHON to the selected native interpreter. The recorded planar controls used BeamZ 0.6.2, JAX 0.9.0 and a separate controller. The packaged default CPU lock describes another tested environment for the earlier benchmark. Use the software versions in the particular export when reproducing its data.

At 24 cells/µm the installed NVIDIA run used 27,648 grid cells and 2,799 steps per excitation on the RTX 3080 Ti Laptop GPU. The straight-guide stage took 20.95 s on CUDA events and the device 7.68 s. These intervals include dispatch and idle gaps. Host-synchronized intervals were 21.85 s and 8.01 s. CPU and GPU transmission and reflection differed by at most 8.65 × 10⁻⁸ in complex amplitude. The maximum qualified phase difference was 2.90 × 10⁻⁷ rad. Two late electric-field snapshots at 197.42 fs and 219.35 fs failed the registered relative tolerance of 0.2%, measuring 1.26% and 27.45%. Their CPU field norms had decayed to 3.84 × 10⁻⁵ and 1.47 × 10⁻⁶ of the peak. The maximum absolute sample differences in these frames were 3.91 × 10⁻⁷ and 3.48 × 10⁻⁷ of the peak CPU field. These data limit cross-device comparisons of the late residual field. On the same GPU, both the unmodified exported Python and the notebook reproduced all 38 native arrays exactly. [GPU export replays](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/75e5311a7d17f7f5155b2284a62541e693b06fbf/docs/verification/beamz-planar-gpu-replay.json). [Registered acceptance criteria](verification/beamz-planar-device-protocol.json) · [Per-frame comparisons and actual timings](verification/beamz-planar-cuda.json).

A separate run exercised a disk, annulus and rotated polygon with a rectangular hole in one editable scene. Native permittivity agreed with the independent geometric check at all 202 sampled cells outside the interface guard. The added shapes changed the full time-dependent Ez field by 13.1% in relative L2 norm. The Python program and notebook each reproduced all 38 arrays exactly for this scene and for the stock CPU gap. [Shape and field checks](verification/beamz-planar-shapes.json) · [Shape replays](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/75e5311a7d17f7f5155b2284a62541e693b06fbf/docs/verification/beamz-planar-shapes-replay.json) · [Gap replays](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/75e5311a7d17f7f5155b2284a62541e693b06fbf/docs/verification/beamz-planar-cpu-replay.json).

## Earlier reference studies

On Linux or WSL2 x86-64 with CPython 3.11, the managed CPU profile creates a
separate environment and verifies its field and mode calculations before
registering it. It uses the 27 exact wheels in the CPU lock.
[Wheel lock](../environment-beamz-cpu-linux-64.lock) · [Offline setup, reuse and rollback checks](verification/v010-beamz-setup.json).

```bash
isophotonix setup beamz-cpu
isophotonix benchmark-beamz --device cpu --output beamz-cpu-run
```

For a fresh offline installation, add `--offline --wheelhouse /path/to/wheels`
to the setup command. Every locked wheel must be in that directory.

For the separately tested JAX CUDA 12 route, install BeamZ and the matching JAX
CUDA runtime in an isolated environment and select its interpreter explicitly.
The driver must expose NVIDIA CUDA to WSL. The solver validates device placement
on the computed field arrays and stops on a mismatch.
[JAX CUDA installation](https://docs.jax.dev/en/latest/installation.html) ·
[BeamZ installation](https://www.beamz.tech/docs/getting-started/).

```bash
python3.11 -m venv .beamz-gpu
.beamz-gpu/bin/python -m pip install 'beamz==0.6.2' 'jax[cuda12]==0.10.2'
.beamz-gpu/bin/python -m pip check
BEAMZ_PYTHON="$PWD/.beamz-gpu/bin/python" isophotonix benchmark-beamz \
  --device gpu --output beamz-gpu-run
```

Each run produces `fields.npz`, `report.json`, a standalone
`run_beamz_reference.py`, and a self-contained `beamz-reference.ipynb`.
Run the exported Python in the same solver environment, specifying the same
`--device` and a fresh `--output` directory. A notebook kernel can use its own
BeamZ installation or a solver interpreter supplied in `BEAMZ_PYTHON`. Both
CPU and GPU replays reproduced every array and the full report byte for byte.
The CPU archive contains 38 arrays. The GPU archive contains 18 and covers
the Maxwell propagation calculation. [Replay checks](verification/v010-beamz-replays.json).

## Measured fields

A homogeneous material of index 1.5 carries a forward wave with vacuum
wavelength 1.55 µm. We initialize continuum electric and magnetic fields at
the staggered positions and half-step times of the Yee grid. BeamZ advances
eight actual Maxwell steps. We measure phase and impedance on the central
row over four material wavelengths, farther from every wall than disturbances
can travel during the measurement. The exported NPZ includes signed complete
final Ez and Hy arrays, their initial measurement rows and the staggered
sampling positions.

| Cells per material wavelength | Measured phase speed (m/s) | Difference from c/n |
| ---: | ---: | ---: |
| 12 | 197,874,956 | 0.9940% |
| 24 | 199,375,007 | 0.2435% |
| 48 | 199,743,192 | 0.0593% |

Both targets produced these speeds. On the finest mesh, impedance differed
from the analytic dielectric impedance by 0.00126%. The maximum relative L2
difference in the complete CPU and GPU fields over the three grids was
1.49 × 10⁻⁸. The GPU produced real float32 arrays on the RTX 3080 Ti Laptop
GPU through BeamZ’s JAX backend. The upstream native CUDA kernels have
separate qualification requirements. [CPU run](verification/v010-beamz-cpu.json) ·
[GPU run](verification/v010-beamz-gpu.json).

## Silicon slab mode

The isolated CPU mode solver also solved a 220 nm thick symmetric slab with
core index 3.48, cladding index 1.44 and wavelength 1.55 µm. We identify the
TE mode by its dominant out-of-plane electric field. Mesh spacings 20, 10, 5
and 2.5 nm preserve the physical layer thickness on the discrete grid. At
2.5 nm the measured effective index was **2.85142053**, the exact even-TE slab
root was **2.85135635** and the published Lumerical MODE value was
**2.84825**. The relative differences are **0.00225%** and **0.11131%**,
respectively. A fifth solve enlarged the aperture from 4 to 6 µm. This
reproduces the uniform slab step of the Ansys design. Coupling efficiency of
the full grating requires a separate calculation. [Ansys example](https://optics.ansys.com/hc/en-us/articles/1500007378182-Inverse-design-of-an-efficient-narrow-band-grating-coupler) ·
[Measured indices and aperture check](verification/v010-beamz-cpu.json).

## Provenance

The tested Linux wheel was published 4 November 2026. Its SHA-256 is
`092d9e0302b12cb37f71d14a514c465570d71d01282e47af2d1e5ed0ca049b9e`.
The official annotated v0.6.2 source tag resolves to
`b2db93f11b6ae94160b7980866106320d2f161f5`. BeamZ is licensed Apache-2.0.
The workbench uses its public solver interface and writes its own reference
study. The upstream validation examples informed the staggered-field method
and the mapping between BeamZ’s polarization label and slab TE.
[PyPI release](https://pypi.org/project/beamz/0.6.2/) ·
[Upstream license](https://github.com/beamzorg/beamz/blob/v0.6.2/LICENSE) ·
[Plane-wave validation](https://github.com/beamzorg/beamz/blob/v0.6.2/tests/validation/analytical/test_plane_wave_dispersion.py) ·
[Slab-mode validation](https://github.com/beamzorg/beamz/blob/v0.6.2/tests/validation/analytical/test_slab_waveguide_modes.py).

The weak 500 nm insert also ran with explicit BeamZ/JAX NVIDIA execution at both mesh spacings. The 24-cell/µm reference and device each evolved 27,648 cells for 2,799 steps, with 69.44 and 27.81 elapsed CUDA seconds. The 48-cell/µm pair each evolved 110,592 cells for 5,597 steps, with 67.95 and 29.78 seconds. These intervals include native compilation, advance and monitor accumulation. Across three wavelengths, CPU and GPU signed through and return amplitudes differed by at most 1.07×10⁻⁷ and 6.33×10⁻⁸ respectively. All three weak reflection phases remained below the published power threshold. At 1550 nm on the finer mesh the measured |r| was 0.00725087 on NVIDIA and 0.00704209 in independent Meep. The wide-gap and null coupons in this experiment retain their separate CPU evidence. [GPU measurements, timing and mask checks](verification/beamz-wide-weak-gpu.json) · [Registered CUDA criteria](verification/beamz-wide-weak-gpu-protocol.json).
