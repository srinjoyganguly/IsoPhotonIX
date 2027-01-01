# Two local modes at the circuit junction

Can a small set of complex amplitudes retain the contribution lost by the [one-mode cascade](circuit01.md)? We tested a conditional model with an extra, locally antisymmetric mode of the isolated rail. It predicts transmission from **one right-upper launch**. Internal reflection was never measured.

## Evidence and timing

The 16 and 20 cells/µm outcomes and equal-length controls were known. Only the mixed 24 cells/µm result was held out here. It was already computing when the local profile test was specified on 2027-01-01 at 10:18:27 UTC. The profile forecast was sealed at 10:21:26. After the straight singular-value failures, a separate power-normalised network test was specified at 10:25:27 and sealed at 10:26:13. The 7,681-step direct result was opened for this audit at 10:47. These are local file times. SHA-256 identifies the original local forecasts.

```text
pre24.json    75918d6fae1b0b2edff2af190c9ee77605617f5094d456cdd2cf9531f7620beb
network.json  f4d72c5d16f3a34d829ef47b8258940d6fc642de6526b5d73bfe3dfae5525ff7
```

This public replay packages the [terminal coefficients and controls](two-mode-weak01.json.gz) after scoring. Use `python -m scripts.two_mode_weak01` at repository root. Add `--details` for signed errors in real/imaginary pairs, outgoing lower/upper left then lower/upper right, increasing frequency. Add `--skrf` for independent Touchstone 2.0 verification with scikit-rf 1.8.0. The default checks the production circuit solver and reimport against direct elimination. For `--raw`, first reproduce the [CPU benchmark](circuit01.md) with its local fields and masks. Use that single-thread CPU environment with CUDA hidden. The local HDF5 and field archives are absent from Git. In the CPU environment use an available core in place of 4 if necessary.

```bash
export JAX_PLATFORMS=cpu MEEP_BACKEND=cpu CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 4 python -m scripts.two_mode_weak01 --raw
```

The replay compares all six network variants with the original signed and singular-value masks. Each mask groups six throughs, six returns, six parity checks and three singular values each for right, left and paired blocks. The held-out column and solver agreement tolerance is 10⁻¹¹. The local extraction initially lost an entry in a float32 block sum, a helper used incompatible denominator axes and one independent overlap check conjugated the wrong operand. Integer block offsets and per-frequency division fixed the two predictor errors before the 24 cells/µm profile seal. Correcting the Hermitian term restored the independent factorisation before the network forecast. Old failed diagnostics remain local.

## Assumptions

For each measured 9.5 µm half, resolve the two central apertures into even and odd transverse templates about each rail's own centre. The 5 × 4 µm PEC Yee solve uses the upper isolated rail at x=0, its staggered material, time dispersion and the native flux quadrature. Positive Ey just above the centre fixes the gauge. Advance along travel by exp(+iβL) with exp(−iωt). For each template use signed Hermitian mutual flux divided by its signed power. Reflecting y swaps rails and changes the local odd sign. The transpose couples the two halves at x=0. Conjugating that transpose fails all 66 nonstraight throughs.

Four internal amplitudes, even lower/upper then odd lower/upper, connect through zero length. The outer TE-like fundamental ports remain at ±9.5 µm. The primary calculation keeps the phase of the [reflected incident overlap](circuit01-xflip.txt) D and multiplies each half's transmission by √|D/P|, where P is the signed real incident flux. In each global rail parity, let r be the external return and t the internal transmission vector. Assume the reciprocal internal block −conj(r) t tᵀ/(tᴴt), zero outside its excited direction. The two nonzero singular values in that parity both equal √(|r|²+tᴴt).

## Limits and misses

In the held-out 1+3 µm case, mixed through complex RMS was 0.01342 against 0.04094 with the original compact model and 0.002694 with the full aperture. All six transmissions, six weak returns and six parity phases pass. Across 14 cases including three straight controls all 84 of each pass. The limits are absolute power 0.035, complex 0.06 and phase 0.12 rad if both powers exceed 0.02, otherwise complex 0.04 without phase. Both parity powers must exceed 0.02 and their phases must agree within 0.12 rad. Removing the second mode passes 62/84 throughs. Swapping rails passes none.

The table counts failed largest singular values above 1.000001. All four choices pass the same observed signed tests.

| Variant | 33 half bins | 42 circuit bins |
|---|---:|---:|
| power | 0 | 0 |
| raw, retain D | 4 | 5 |
| power_zero, zero internal return | 3 | 1 |
| raw_zero, both changes | 10 | 7 |

The extra mode predicts 24/24 local odd propagation phases over the isolated 9.5 µm continuation to 0.12 rad. The even rate passes one and cladding none. This does not establish pure propagation. Relative electric residual reaches 0.5655, above 0.06. The incident template errors are below 0.038. Wall displacement from the 4 × 3 µm control changes the phase by at most 0.00692 rad. The simulated outputs cannot identify the backward block. No raw convergence, fabrication, general circuit or physical passivity claim follows.
