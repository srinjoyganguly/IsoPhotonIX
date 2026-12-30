# Weak-channel replay

Run from the checkout with one pinned CPU per process, CUDA hidden and BLAS,
MKL and OpenMP each limited to one thread. Set PYTHONPATH to
`.:src:scripts`. Full replay requires the original signed mode archives in
`datasets/vector-mode-eme`, the native references in `datasets/weak-port-window`
and the fresh files under `datasets/weak30`. The tracked gzip files contain
JSON summaries. Replaying them checks the local hashes and numerical outputs.
Timing and acquisition hashes identify individual runs.

For a fresh acquisition in an empty `datasets/weak30`, run each module with
`python -m scripts.MODULE`. Substitute the following module names and arguments.

* With the pinned CPU Meep build, use `measure_weak30 500` and
  `measure_weak30 460`. These move the interface by opposite half cells.
* With NumPy and SciPy, run `solve_weak30 24` and `solve_weak30 32`.
  Run `solve_weakgrid30 48` and `solve_weakgrid30 72` separately. Both
  projector experiments place the interface at zero. The first pair specifies
  cells per micrometre. The second pair specifies layers through the silicon.
* With Meep, run `measure_weakmesh30 sources`, then the same module with
  `straight 500`, `straight 460`, `step 500` and `step 460`, in that order.
  Both straight calibrations must pass before either step.
* In the Meep environment run `review_weak30`, then `review_weakgrid30`
  with each of `grid`, `mesh` and `joint`.
* To test monitor sampling, run `decimate_weak30 32`, `decimate_weak30 40`
  and `decimate_weak30 review` with Meep.
* For the triggered closed-surface test, run `balance_weak30 32`,
  `balance_weak30 40` and `balance_weak30 review`.
* For the material and timing diagnostics, run `contrast_weak30` with
  `callback`, `block`, `off` and `review` in turn. The `block` and `off`
  controls do not carry source qualification.
* For the analytic study run `measure_weaksolid30 maps`, then
  `retry_weaksolid30 priority maps`. Both stop at the material check.
  Retain their masks. Continue with
  `retry_weaksolid30 prism` followed in turn by `maps`, `source 500`,
  `source 460`, `admit` and three integers for each drive. Give the
  resolution (32 or 40), input width and output width in nm. Complete
  both straights before either step for each mesh. Finish with
  `review_weaksolid30`. The supplementary `solid.json` in each run
  identifies the analytic model used with the shared source and detector code.
  The resulting study lists 32 then 40 cells per micrometre, and 500 then
  460 nm inputs. At each mesh `box` lists both straights then both steps.
  `reaction` compares the local Lorentz readout with subtracted reflection
  by complex distance and relative magnitude error. `drift` compares the
  meshes at the junction by the same two errors, calibrated power change
  and through phase change in radians. The three model comparisons report
  power and phase differences then both reflection errors at the monitors.
* At 48 cells per micrometre run `refine_weaksolid30 maps`,
  `resolve_weakfine30 1 maps` and `match_weakfine30 maps`. Each stops
  with a material error. The last case has five collinear segments per
  long half-edge. The two- and four-segment membership failures are
  described in the match protocol. The rejected archive gives all six
  cut errors in each direction. Run `match_weakfine30 blocks` separately
  to check the static block seam. No r48 deployment or propagation.
* Run `cross_weaksource30` with each triple of prism mesh (32, 40),
  MPB resolution (64, 80) and width in nm (500, 460). Finish with
  `review_weaksource30`. The order above is slow to fast in `cases`.
  Each band's metrics are index, minimum signed-field overlap magnitude
  and identity margin. Q rows index the simulation mesh and columns the
  MPB resolution. Both increasing-resolution contrasts are reported.
* Run `measure_weakcut30` for every triple of mesh (32, 40), MPB grid
  (64, 80, 160) and square aperture (5, 6.5, 8 µm), then
  `review_weakcut30`. The probe concerns the 460 nm lead only.
  In increasing aperture order `first` gives band-1 index, overlap
  and margin, `second` gives band-2 index, `bands` identifies the
  admitted bands and `p` compares signed axial power in the central
  5 µm square to the full aperture. Verified bands resume separately.
* Run `measure_weakpitch30` with each integer from 0 to 7 then
  `review`. Each row records simulation mesh, requested MPB resolution,
  aperture and predicted sample count. When `pitch_ok` holds, divide
  the count by the aperture for the measured samples per micrometre.
  This test concerns interpolation. The light-line gate still applies.
* Run `direct_weakmpb30` with indices 0 through 3, then `review`.
  These standalone block calculations use the four measured grid counts
  at apertures 5, 6, 6.5 and 8 µm. Each index change is relative to the
  matched r32 native source. The two final deltas compare 8 µm to 6.5 µm
  and to common-grid 72 respectively.
* For the analytic refinement use `refine_weakmpb30 120` followed by
  `8`, `10` and `review` in turn. After the recorded failure repeat with
  160. The final deltas compare 10 µm to 8 µm and to common-grid 72.
  The 160-cell pair passes those two tests. The index shifts from 120 to
  160 cells per micrometre are still −9.71 × 10⁻⁵ at both apertures,
  larger than the 8 × 10⁻⁵ tolerance. Mesh convergence remains open.
* Run `limit_weakmpb30 acquire` then `limit_weakmpb30 review`. For the
  fixed 8 µm periodic square, 200 cells/µm gives n = 1.468904892.
  Its changes from 160 and from common-grid 72 (16 µm with absorbing
  layers) are −1.0553 × 10⁻⁵ and −5.3604 × 10⁻⁵. Both pass. The prior
  120 to 160 change still blocks two successive passes. The 200 grid
  places the block faces at integer offsets. The finer pitch and new
  alignment vary together. Memory limited this test to one aperture.
* Run `quad_weakmpb30` with `120`, `160` and `review` in order. With
  MPB `mesh_size` changed from 3 to 9, both resolutions reproduce their
  earlier scalar dielectric and two-band E/H archives byte for byte.
  The −9.7132 × 10⁻⁵ drift persists. This tests sensitivity to one setting.
  [MPB 1.12](https://github.com/NanoComp/mpb/blob/master/NEWS.md#mpb-112)
  documents 1 as the setting to disable smoothing. Neither arm tests
  that switch. [Grid spacing](https://mpb.readthedocs.io/en/latest/Python_User_Interface/)
  follows `resolution`. These straight guides cannot qualify the junction.

The source study also records a post hoc decomposition of the prism
transmission at the 5 µm aperture and final epoch. Each `NFCMPI` row gives
six factors in that order. Use native axial transmission N, receiving
straight power fraction F, centred-field to native output flux ratio C
(relative to the output straight) and ratio M of forward MPB fractions
(output straight over input straight). Their product NFCM reproduces the
calibrated modal power. The centred axial transmission P and incident
straight projection fraction I give raw power PF/I. Fractions use the
symmetrised conjugate Poynting product. The projected residual carries
the complementary signed power, which can include radiation and numerical
mismatch. The study keeps the original decisions.

In the common-grid records `face` is the raw r32-basis matrix.
`face_common` uses the original r24 signs. Both phases are reported.
`gauge_check` gives the archived gauge reconstruction error followed by
the raw r32 and corrected r24 overlap magnitudes and phase angles in radians.

For interrupted Meep drives with a verified checkpoint, append `--resume`
for the translation and diagnostic cases, `--mode resume` for
`measure_weakmesh30` or `resume` for `retry_weaksolid30`.
The projector solvers verify stored iterations on restart.
