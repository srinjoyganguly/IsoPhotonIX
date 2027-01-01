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
