# Weak strip verification

Run from the checkout. Full replay uses the archived signed modes and
`datasets/weak30` from [the parent study](vector-eme-weak30.md), plus
`datasets/weak01`. Timings and file hashes identify individual acquisitions.
A fresh solve changes the receipts. Keep those separate from the originals.
For the small controls without native solvers run
`.venv/bin/python -m unittest discover -s tests -p test_weak01.py`.

```sh
export PYTHONPATH=.:scripts:src:tests PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu UCX_TLS=self
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
weak_port() {
    taskset -c 4 .local/meep-conda/bin/python -B -m "scripts.$1" "${@:2}"
}
```

Use one process at a time. The mesh unit is cells/µm.
These are simulations in silica at 1550 nm.

## Registration

Run `weak_port register_weak01 80 i j` for 00, 22, 10, 01 and 11 in order,
giving i and j separately in half cells. The original centred control
saved its root and fields before NumPy 2.4.6 rejected `trapz`.
The replay uses `trapezoid` and checks a separately weighted sum.
Both 00 and 22 exit with a failed parity control. The unrestricted
indices agree within 2.34 × 10⁻¹⁴, but differ from the old even-even
index by 8.49 × 10⁻⁶ against 10⁻⁶. Do not run 120 or 160.

`weak_port review_register_weak01` checks all six differences
(second minus first in combinations of 00, 10, 01, 11) and all four
errors against common-grid 72. Only 2/6 and 1/4 respectively meet
8 × 10⁻⁵. The mean index is diagnostic.

## Spectral controls

Run `weak_port parity_weak01 N b` for (640,1), (625,1), (640,3)
and (625,3), then `weak_port parity_weak01 review` and
`weak_port fold_weak01`. Band 1 uses even-even mirrors and band 3
has no restriction. The two sizes also differ in aperture and registration.
Compare only within each size. Relative curls use cycles/µm. The independent
H and D reconstruction checks the endpoint convention against the
[upstream Fourier indexing](https://github.com/NanoComp/mpb/blob/master/src/maxwell/maxwell.c#L392-L420).

The original odd-array FFT control failed. For the positive exponential
basis the native list runs through +320 on 640 points and +313 on 625
points before wrapping. Recover each transverse harmonic by summing
−f Re(H* × D) and |H|² separately over the other axis, dividing these
sums and multiplying by the period. The unrestricted harmonics agree to
1.68 × 10⁻¹⁰ bins. With these frequencies the relative Faraday residual
is 6.99 × 10⁻⁶ and 4.90 × 10⁻⁶ without mirrors. With mirrors it is
0.12531 and 0.01184. The exceptional lines carry 96.69% and 96.79%
of the latter residual energy. The 625-band-3 field run resumed from its
verified root after an external termination. The cause is unknown.

### A separate symmetric Fourier solve

Run `weak_port project_weak01 N b` on all four starts above and
`weak_port project_weak01 review`. The original `56b6d5c` acquired
all four before JSON rejected a NumPy boolean. The corrected reader
keeps those archives read-only. Stage j of each case stores its own
axial k and Fourier H. In the two starts for each size, retain the same
reflection-invariant subspace by removing ±ceil(N/2) modulo N on both
transverse axes. Enforce the tensor reflection test independently.
A 63-point, 310 × 190 nm pilot at 20 cells/µm and k = 0.95 cycles/µm
had four asymmetric corners and stalled at residual 0.0675. Both target grids pass the tensor test.

For the real wavevector Q = (k, g_y, g_z) in cycles/µm, apply
−Q × FFT[ε⁻¹ IFFT(Q × H)] and check the eigenvalue f². Each trace gives
index, iteration, minimisation residual, relative frequency error,
recomputed projected residual and omitted residual norm relative to f²H.
Compare the power integral with the centred derivative of the Rayleigh
quotient divided by 2f. The two starts agree in n to 1.49 × 10⁻¹⁰
on 640 points and 2.89 × 10⁻¹⁴ on 625 points. Projected residuals are
below 10⁻⁸. Omitted norms reach 0.1523 and 0.02634, respectively.
Errors against common-grid 72 remain −0.0001325 and −0.0002857.
This resolves the start dependence only for this projected operator.

## Guide and pulse controls

`weak_port pilot_weak01` preserves a failed signed comparison on the
16-cell/µm, 6 µm box pilot. The initial sampler used the wrong transverse
coordinates for both magnetic fields. Pairing Hz with Ey and Hy with Ez
raised the overlap from 0.499508 to 0.999029 on identical fields.
The pulse check uses vacuum at 8 cells/µm. Its native six-face residual
is −0.009332 and its staggered residual is −0.00001768.
[Meep's native flux](https://github.com/NanoComp/meep/blob/v1.35.0/src/dft.cpp#L555-L590)
uses weighted field products. On the axial cuts compare the mean of
the two adjacent products with the product of the mean fields.
Keep both decisions.

Run `weak_port map_weak01 maps` then `weak_port map_weak01 sources`.
For every combination of r = 32, 40, input width w = 500, 460 nm and
box L = 8, 10 µm, run `weak_port phase_weak01 r w L`. Finish with
`weak_port flux_weak01 controls`.

The dielectric rule is harmonic along each field component and arithmetic
over the two transverse dimensions of its cell. All 24,066 native tensor
rows agree with independently split sub-boxes to 2.28 × 10⁻¹⁵.
All four native MPB admissions pass. The phase predictor keeps the
actual time step and axial difference stencil. Extending the PEC box
from 8 to 10 µm changes n by at most 2.45 × 10⁻⁵. The r32→40 shifts
of −0.004014 and −0.000984 still exceed 8 × 10⁻⁵ for the 500 and 460 nm
ports. Preserve these separate convergence failures.

## Refined straight leads

Run `weak_port guide_weak01 low`, then replace `low` by
100, 200, 300, 400, 500 and finally `review`. Keep the pitch uniform
through the core and the first 400 nm from the origin. The graded
exterior at r32 and r40 gives n within 1.09 × 10⁻⁵ of the two uniform
boxes. All 32 field, area, residual and sign controls pass.

The [lead series](guide-weak01.json.gz) aligns each dielectric boundary
to the mesh. From r300 through r500 in 8 and 10 µm PEC boxes, the two
successive shifts fall within 5.35 × 10⁻⁵. With the common-grid 72
interface fixed, the corresponding changes in the propagated 20 µm
matrix stay below 0.00723 and 0.00362. At r500 the 10 µm index errors
are +5.64 × 10⁻⁵ and +5.82 × 10⁻⁵. The 460 nm guide in 8 µm misses
the 8 × 10⁻⁵ limit at +8.57 × 10⁻⁵. These tests isolate the phase
supplied by the leads. They do not measure junction coupling.

## Native launch, independent receivers

First run `weak_port modal_weak01 profiles`. At r32 and then r40, run
`weak_port flux_weak01 new r a b` and `weak_port flux_weak01 verify r a b`
for (a,b) = (500,500), (460,460), (500,460), (460,500) nm in order.
Use `resume` only for an interrupted run with a verified checkpoint
and no completed epochs. Both straights must pass the original purity
tests before the junctions. Check each with `weak_port modal_weak01 r a`.
The MPB source drives Meep in a 6 µm cube. All cases record signed
fields at both epochs, after 4277 and 6197 steps at r32 or after 5346
and 7746 steps at r40. Finish with `weak_port flux_weak01 review`,
`weak_port modal_weak01 review` and `weak_port mirror_weak01 review`.

The native six-face readings and field arrays are direct simulator
outputs. The Yee fluxes, amplitudes and indices are independent
reductions of the same run. Integrate crossed E and H at their shared
tangential sites. Weight integer edge sites by one half and interior
half-cell sites by one. For the signed receiver, normalise the projected
forward guide to unit power with H averaged to the E plane. The forward
and backward amplitudes are half the sum and difference of the two
cross-power products. Subtract the input straight coherently for r.
Divide both amplitudes by the incident straight forward amplitude.
Leave residual signed power in the balance. Infer the phase index
between x = −1.25 and +1.25 µm using the principal phase plus 4π.

The [legacy comparisons](flux-weak01.json.gz) pass the reference
matrix checks. The mesh changes in calibrated power are +0.013146
and +0.016747, in 500→460 and 460→500 order. Both fail 0.005.
Native six-face closure passes 14/16 epochs. The two failures are
the 460→500 direction at r32. The centred-field ratio also fails
on all four junction runs. The complete box test passes only the
four straights. The separate staggered six-face test passes all
16 epochs with a maximum absolute closure of 3.554 × 10⁻⁵.

The [matched projection](modal-weak01.json.gz) gives these results.

| r | 500 nm Δn | 460 nm Δn | 500→460 T | 460→500 T |
|---|---:|---:|---:|---:|
| 32 | −0.00001429 | −0.00029838 | 0.953912 | 0.924780 |
| 40 | −0.00001508 | −0.00027756 | 0.951593 | 0.940431 |

Δn is the final measured phase index minus the prediction for that
finite Yee grid in a 10 µm PEC box. All four are closer to that
prediction than to the MPB launch index. Both 460 nm differences
still fail 8 × 10⁻⁵. T is the square of the projected transmission
magnitude. Its r32→40 change meets 0.005 only in the 500→460
direction. All four local comparisons with common-grid 72 pass.
After 20 µm of propagation, the largest absolute difference between
corresponding matrix entries is 0.39105 against 0.02.

The full-plane average of the adjacent Poynting integrals misses
Meep's native flux even where the mean fields exactly match. The
Poynting maps disagree under reflection only on the two samples
flanking each mirror. The r32 500 nm straight informed the separate
[mirror rule](mirror-weak01.json), frozen while the second drive was
running and before inspecting its results. Run `weak_port mirror_weak01 r`
for r = 8, 32, 40. Native integration chunks weight the represented
quadrant by four with 7/8 and 1/8 on each internal pair. The outer
edge retains its normal 7/8 and 1/8 weights. Both 5 µm apertures
match these weights within 3.47 × 10⁻¹⁶ in cell units.

All 16 full-plane paired tests miss 10⁻⁸ with power errors up to
1.48 × 10⁻⁷. The [reconstructed native sum](mirror-weak01.json.gz)
agrees to 8.66 × 10⁻¹⁵ in power and 1.56 × 10⁻¹⁴ in ratio across
both calibration epochs and all 14 held-out epochs. This explains
the instrument's arithmetic. It cannot improve native wall closure.

## Moving the PEC wall and separating phase from scattering

Run `weak_port extent_weak01 r` for 300 and 400. At 500 the two
ordinary 12 µm solves succeeded before SuperLU ran out of memory
on the 454-interval exterior. The original virtual memory cap was
2,900,000 KiB. The minimum-degree recovery `weak_port order_weak01 500`
also exhausted memory, on the first 403-interval control. Keep both
[failures](nested-weak01.json). To replay without repeating memory
failures on a fresh copy, regenerate just the two successful ordinary
12 µm cases after r300 and r400.

```sh
taskset -c 4 .local/meep-conda/bin/python -B - <<'END'
from scripts import extent_weak01 as e
from unittest.mock import patch
g = e.g
with g.p.model.session() as (_,s,_,_):
    with patch.object(g,"PLAN",e.PLAN), patch.object(g,"ROOT",g.ROOT.parent/"extent"):
        for w in s.W:
            print(g.case(s,500,w,12,False,True))
END
```

Run `weak_port order_weak01 nested 500`, then
`weak_port order_weak01 nested review`. This permutes the exact same
matrix on both axes, placing each separator after both of its subdomains.
The maximum first-solve relative residual is 1.95 × 10⁻¹¹.
The two successful controls replay within 3.02 × 10⁻¹³ in n.
All [30 checks](extent-weak01.json.gz) over 10, 12 and 14 µm pass.
The largest index span across walls and exterior meshes is 7.42 × 10⁻⁶.
The largest r500 absolute error is 5.82 × 10⁻⁵. The 8 µm miss stands.

Run `weak_port cross_weak01 native`. The [crossed calculation](cross-weak01.json.gz)
uses six archived second-order FEM pairs in 12 and 16 µm boxes, with
20 and 28 layers and flipped 28-layer meshes. All six agree with all
six enlarged-box r500 pairs within 6.05 × 10⁻⁵.

Let F be the measured junction matrix referred to x = 0 and P the
entrywise phase factor to reach 20 µm on each side. Split Δ(FP) into
mean(F) ΔP and ΔF mean(P). Their maximum entry magnitudes are 0.391259
and 0.008832. The complex sum recovers the actual change to 8.89 × 10⁻¹⁷.
Fixing F to common-grid 72 gives 0.387652. Using the two measured F
and replacing only P by the 36 pairs of independent FEM predictions
gives 0.008893–0.009144 against 0.02. Lead phase dominates the 20 µm
change. These are counterfactual propagations. Measured drift and
the failed power gates remain unchanged.

## Electric and magnetic currents

Run `weak_port sheet_pilot_weak01` then `weak_port trace_weak01`.
The first attempt at a uniform periodic source used infinite width
and failed before stepping. Passing the 1 µm period exposed zero Ez
point DFTs and invalid ratios. The repeat keeps those zeros and stores
undefined ratios as null. The Ez receiver sits exactly on a Yee node.
The Ey receiver lies between nodes in y.

The [second test](trace-weak01.json) sums the live field at the same
points with exp(+iωt) Δt/√(2π) once per time step. Taking the middle
sample or pair on a two-cell line gives the same signed complex values
within 9.93 × 10⁻¹⁶ of the right-hand reference. A centred DFT divided
by cos²(β Δx/2) to account for two spatial averages agrees within
1.97 × 10⁻⁶. These three checks pass for both polarisations, both
meshes, the matched and electric-only launches and both epochs.
With both sheet currents the largest left/right amplitude ratio is
1.27 × 10⁻⁵. The largest absolute phase-index error is 1.02 × 10⁻⁵.
The original point readings still fail.

Run `weak_port wire_weak01 new` then `weak_port wire_weak01 verify`.
With the complete native comparison available, run
`weak_port sheet_weak01 controls`. This rechecks all eight control drives.
The new source uses the signed Yee fields with the same aperture, spectrum,
PML and detector setup. With x increasing to the right, J = x̂ × H at
x₀ = −1.875 µm and M = −x̂ × E at x₀ − h/2, where h is the mesh pitch.
Undo the receiver cosine on H and include exp(−iβh/2) for the magnetic
field feeding J. The native MPB files still define a reference receiver.

Use `weak_port sheet_weak01 new r a b`, then `verify` in place of `new`.
Run r32 and r40 for the 460 nm straight then the 500 nm straight. Run
both directions at r32 then r40 only after both purity checks. The
r40 460 nm straight was interrupted at exit 143. Its `resume` invocation
verified and restored the fields and DFTs at step 3072. Finish with
`weak_port review_sheet_weak01` and `weak_port cross_weak01 sheet`.

| Signed r40 minus r32 change in T | 500→460 nm | 460→500 nm |
|---|---:|---:|
| MPB launch, native calibration | +0.013146 | +0.016747 |
| MPB launch, Yee receiver | −0.002319 | +0.015652 |
| Sheet launch, native calibration | +0.004038 | +0.005148 |
| Sheet launch, Yee receiver | +0.003703 | +0.003833 |

The [sheet launches](sheet-weak01.json.gz) meet both 0.005 tests
with the matched receiver. The native reverse calibration still fails.
For the matched receiver, signed transmission phase changes are
−5.25 × 10⁻⁶ and +1.138 × 10⁻⁴ rad. The four comparisons to common-grid
72 pass. Native closure passes 12/16 and the full legacy box check
passes 4/8. Full-plane paired powers, the mirror reconstruction and
Yee closure pass all 16 epochs. The largest Yee residual is 3.82 × 10⁻⁶.

The two 460 nm index errors improve to −1.52 × 10⁻⁴ and −1.59 × 10⁻⁴,
still outside tolerance. The 20 µm difference is 0.390866. Its
[phase and interface terms](cross-sheet-weak01.json.gz) reach
0.390969 and 0.001938 respectively. Crossed FEM values give
0.001976–0.002016 for the hypothetical 20 µm difference.

Run `weak_port factor_weak01` to repeat the [post hoc attribution](factor-weak01.json.gz).
Use the [six factors and power denominators](vector-eme-weak30.md)
and average each factor's signed contribution over all 24 replacement
orders. In the reverse sheet case the four contributions to ΔT are
+0.0007694 from axial power, +0.0038034 from the receiving projection,
−0.0000414 from the centred/native ratio and +0.0006164 from the
MPB fraction ratio. Fixing N, F or M separately at either endpoint
would move the total inside 0.005. These factors are correlated.

## Native receivers

The [receiver study](receiver-weak01.json) uses the archived 6 µm sheet
launches at ±1.25 µm, before any lead-phase removal. Repeat with
`weak_port receiver_weak01 pilot`, then
`weak_port receiver_weak01 solve r w h` in separate processes for
(32,500,64), (32,460,64), (40,500,80), (40,460,80), (40,500,64),
(40,460,64), then `weak_port receiver_weak01 review`.
Widths w are in nm and h sets the MPB receiver in cells/µm.
Replay also checks the preserved [native failure records](isolate-weak01.json).

A development pilot initially omitted the mirror signs on some native
chunks. The corrected packing reverses Ey and Hz on reflection in y
and Ez and Hy on reflection in z. Silica at r8 and a guide at r16 give
relative complex buffer errors ≤5.68 × 10⁻¹⁶ for both fields on both faces.
Original automatic sampling used strides 42 and 53. Both native coefficients
and both net powers were recorded directly. Only the input flux buffer
survives for exact replay. The stride-one calculation reconstructs both
buffers from simultaneous adjacent E,H samples, checks their powers
against direct measurements and recomputes coefficients.

The first h80 crossover at r32/500 in `27b9d05` failed identity.
The coefficient routine gave n = 2.354016 while the signed mode gave
1.484109, on both strides before and after the signed solve. A
[tighter tolerance](tolerance-weak01.json) in `888ee52` left the
58.6% error. At r32/460 the same program ended on signal 11 after
the h64 control. GNU time's final zero status conflicts with its
signal header. The exact native call was not recorded. This excludes
the fixed h80 score. The interrupted r40/460 matched detector was
rerun from the beginning after the host restart.

[Signed comparisons](receiver-weak01.json.gz) list centred field sampling
as automatic then every-step, with power calibration in order automatic,
every-step 2r, every-step h64, unavailable h80. Replaying the original
inputs reproduced flux, wavenumber and forward coefficient power within
4.45 × 10⁻¹⁶ relative. The six admitted stride-one cases reproduced
native flux within 1.12 × 10⁻¹⁵ and signed mode k within 1.71 × 10⁻⁹.

| Field and power settings | ΔT 500→460 | ΔT 460→500 |
|---|---:|---:|
| Original automatic 2r | +0.004038 | +0.005148 |
| Automatic fields, stride-one 2r power | +0.003500 | +0.004585 |
| Stride-one fields, automatic 2r power | +0.004187 | +0.004978 |
| Both stride-one 2r | +0.003649 | +0.004415 |
| Both stride-one h64 | +0.002431 | +0.005049 |

Both stride-one 2r mesh differences pass all local diagnostic gates.
The signed phase changes at these physical planes are −0.025429 and
−0.025214 rad. Fixed h64 fails the reverse power gate. Mixed settings
measure sensitivity only. The original reverse failure stands.

## Transverse extent

Repeat `weak_port wall_weak01 new r L` for r = 32, 40 at source widths
L = 5, 7 µm in turn. Replace `new` with `verify` for completed trials or
`resume` for interrupted ones, then run `weak_port wall_weak01 review`.
Recoveries used 2048 and 5120 steps for the 5 µm launches. After the
host restart r40/7 resumed from 5120, replaying the stored 5346-step
epoch. Run times on resumed records cover only the restarted segment.

With the same 5 µm source, displacing the side absorbers by 1 µm altered
the final index errors by less than 4 × 10⁻⁹. Enlarging the receiver to
7 µm on the same fields reduced the errors from −1.524 and −1.589
to −0.464 and −0.485, in units of 10⁻⁴ for r32 and r40.
With both apertures at 7 µm, the errors were −3.152 and −3.353 × 10⁻⁵.
All eight [central Yee balances](wall-weak01.json.gz) pass, with maximum
absolute residual 3.77 × 10⁻⁶. The 7 µm source gives central 5 µm axial
ratios above unity, accompanied by inward transverse power.

## New direct flux measurements

Run `weak_port live_weak01 new r w` for all four (r,w) pairs from
{32,40} × {500,460}. Use `verify` for completed acquisitions, then
`weak_port live_weak01 review`. Each trial reruns the original sheet
straight on the 6 µm cube. These use the same native solver and source.
They check the detector reconstruction by direct propagation, including
the magnetic half-cell offset, six material cuts and both epoch clocks.
The step fields still come from the original simultaneous measurements.

All four [straight replays](live-weak01.json.gz) passed. Across both
times and planes, maximum relative complex buffer errors were
5.37 × 10⁻¹⁵ for E and zero for H. The direct forward powers agreed
within 8.89 × 10⁻¹⁶ relative. Both mesh changes in T from the
stride-one 2r analysis were reproduced within 8.89 × 10⁻¹⁶ absolute.

## Wider held-out junction

Run `weak_port span_weak01 static`, then
`weak_port span_weak01 new r a b` at both meshes for each pair
(500,500), (460,500), (500,460), in order. The 460 nm leads are reused
from the wall study. Use `verify` to audit completed fields.
Run `weak_port span_weak01 review`, then `weak_port polar_weak01`.
The first static attempt accessed a missing restart path. Two subsequent
preflight checks rejected roundoff differences up to 4.45 × 10⁻¹⁶.
The profile values were identical. Restoring contiguous storage on
the transposed arrays reproduced both original readouts exactly.

For [the 7 µm source and receiver](span-review-weak01.json.gz),
the 500 nm index errors at final time were −2.31 and −2.93 × 10⁻⁷.
All four straight guides met the prediction gate at both epochs. For
500→460 and 460→500 nm respectively, measured r40 minus r32 changes
in T are +0.003761 and +0.003803. After removing measured lead phases,
signed phase changes at the junction are +1.04 × 10⁻⁵ and
+9.94 × 10⁻⁵ rad. Both mesh and all four reference checks pass locally.
All 16 central power balances pass, with maximum residual 3.79 × 10⁻⁶.

The independent extraction holds the signed guide fields fixed. Recover
each overlap from four signed powers of field plus basis multiplied
by 1, i, −1 and −i, using the polarisation identity. Reverse H and
negate the result for the backward amplitude. Over both apertures,
128 complex amplitudes agree within 9.16 × 10⁻¹⁶ absolute.

## External lead lengths

Run `weak_port hybrid_weak01`. The [comparison](hybrid-weak01.json.gz)
retains the measured local matrix and changes only the propagation
outside it. Both external lengths vary independently from 0 to 20 µm.
For each entry, real lead phases give an interval of phase differences.
The largest chord occurs at an endpoint or at opposite phases.
The reference has complex propagation constants. Add the maximum
radial excursion to bound the difference, and independently check
complex diagonal propagation on all 201² length pairs.

Measured lead indices give a diameter of 0.008671 including the reference.
The r32/r40 extrapolation differs by 0.389127 at two 20 µm leads,
above 0.02. Its worst through-phase change is −0.40536 rad and its
largest complex reflection difference 0.006141, also outside limits.

The six independent FEM index pairs reduce the diameter including
the reference to 1.024 × 10⁻⁵. All 36 cross-mesh and 12 reference
comparisons pass the separate hybrid tests. Worst entry bounds are
0.002004 and 0.002153 respectively. This tests a propagation model
using measured local scattering from simulations. The original
FEM qualification and raw 3D mesh discrepancy remain open.
