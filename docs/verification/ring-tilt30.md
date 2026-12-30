# Will one angular harmonic predict a withheld tangent?

Before measuring the 2:1 rail use the axial and diagonal records at 40fdb94 to predict the signed vertical index change. Square symmetry permits cos(4θ) as its first nonconstant term. This hypothesis gives the axial value plus sin²(2θ) times the diagonal minus axial difference. At atan(1/2) the factor is exactly 16/25. Require all crop-matched combinations of both diagonal and both new subcell phases within 0.0005 in index and 0.30 nm using both prior group indices. Retain each negative result. Separately compare each new tangent with the original recorded peak motion at 0.30 nm. No fitted weights, ring correction, or acceptance transfer.

Use the ring-oblique30 rules with p=2j−i, Bloch angle βh(2i+j)/√5, outward normal (−1,2)/√5, period chart centred at R√5/h−0.5 and again 0.5 higher in p. Require both crops on both vertical placements at 24 and 28 cells/µm. Align the in-plane transverse fields using linear interpolation and Bloch phase. Require homogeneous dispersion, Hermiticity and direct stencil checks at 10⁻¹⁰, positive root slope, overlap >0.95, transverse fraction >0.65 and residuals ≤10⁻⁸. Repeat the pair, gradient and crop gates. Independently bracket a smaller-crop root on each mesh with the dual formulation to ±10⁻⁶ in index.

Freeze the forecast, solver and inputs locally before the first solve. One CPU, 1850 MiB address-space limit. Preserve failed attempts separately when correcting software or changing a sparse ordering. Reject incomplete sweeps.

## Test on the withheld angle

[Results](ring-tilt30.json.gz) published after local registration. SHA-256 of the text through “sweeps.” with one LF `abfa281d3c5b846eaaaca1497e414af2162fdd4a450913353675bedbeb46b42b`, forecast `c9580b4c28f4971db347d815f8d87610da737ef8fae06f6d0e2238eedd60eeb0`.

From the checkout with SciPy 1.17.1 and Bash

```sh
set -e
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
D=$(mktemp -d)
for t in predict {24,28}-{0,1}{0,1}{0,1} review; do
  python -m scripts.ring_tilt30 datasets "$D" "$t"
done
```

Digits select transverse phase, crop and height. All 16 numerical controls and both dual brackets pass. Independent polygon clipping agrees within 3.1 × 10⁻¹⁴ in diagonal inverse permittivity.

At 24 cells/µm the harmonic passes 2/8 index and 12/16 motion tests. Translation changes the direct prediction from −5.443…−5.428 to −5.076…−5.062 nm. Only 4/8 shifts match the registered peak. At 28 the ranges are +8.582…+8.597 and +8.638…+8.652 nm. All three tests pass there (8/8, 16/16 and 8/8).

The first harmonic fails across meshes. These straight rails cannot identify the loaded-ring mechanism. All prior failures stand.
