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

In the common-grid records `face` is the raw r32-basis matrix.
`face_common` uses the original r24 signs. Both phases are reported.
`gauge_check` gives the archived gauge reconstruction error followed by
the raw r32 and corrected r24 overlap magnitudes and phase angles in radians.

For interrupted Meep drives with a verified checkpoint, append `--resume`
for the translation and diagnostic cases, `--mode resume` for
`measure_weakmesh30` or `resume` for `retry_weaksolid30`.
The projector solvers verify stored iterations on restart.
