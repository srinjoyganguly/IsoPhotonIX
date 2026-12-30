# Separating stored energy, end-window power and decay of a fitted line

The passive ring is simulated twice at each mesh. Only the bus changes. Time starts at the registered end of the Gaussian source, so all three 100 µm/c windows use the passive decay. The six outward surface powers and the two subapertures in the x faces are signed. Every flux rate here divides a time-integrated power by the matching time integral of stored energy. Frequencies use cycles/µm and energy decay rates use c/µm.

## What the control rules out

Every one of the 12 energy windows passes. Maximum six-face closure errors are 9.35% at 24 and 5.22% at 32 cells/µm. The loaded minus isolated end-window rate changes by less than 3% between meshes at all three starting times. Yet none of the 48 required comparisons establishes agreement within 10% with the lower fitted line. In 45 available comparisons the discrepancy ranges from 0.000230 to 0.000356 c/µm. The remaining three are unresolved.

For each load the difference between fitted pole rate and end-window rate is the sum of five terms.

1. Pole rate minus log-energy rate.
2. Log-energy rate minus total flux rate.
3. Outward x flux rate outside the two end windows.
4. Outward y flux rate.
5. Outward z flux rate.

Subtracting isolated from loaded values preserves the identity. In the available comparisons the x remainder explains 43–67% of the discrepancy. No term satisfies the 80% rule throughout. This budget does not separate guided power from radiation.

## Why three paired estimates are unavailable

At 32 cells/µm, excluding the east receiver left one conjugate pair and two real roots in all three rank-four windows under both loads. The original program stopped with an unresolved Hankel subspace. The revised scorer keeps those six failures in every required denominator. It returns null for unavailable estimates and applies the unchanged tests to the remaining observations. It reproduces all six complete stages at 16, 20 and 24 cells/µm exactly.

The separately registered offset test resolves all six missing estimates. It estimates oscillatory lines from first differences, independently fits a stationary component and the two oscillations to the original fields, then tests predictions on undifferenced data. The worst receiver error per held-out window did not increase in 12/12 cases. On this diagnostic the 24-to-32 mesh checks pass for 48/48 rates and 24/24 rate increments. The 32-cell isolated field still misses the 5% training and prediction tests and the loaded rate spread still exceeds 5%. The end-window mismatch persists. No coupling constant is qualified.

## Source intervention

The truncated Gaussian dipole starts at a nonzero value. Applying its forward difference at electric-current half steps leaves a longitudinal field. A homogeneous Yee-grid projection predicts the north offset within 2.41% for all eight records. The earlier zero-time hypothesis failed the periodic cube test by up to 7.29%. Both time conventions miss the independent 10⁻⁹ cumulative-current tolerance at r24. Using shared endpoints reduces that discrepancy below 2 × 10⁻¹³.

After the new r8 split control, setting `is_integrated=True` on both r16 acquisitions reduced the mean north offset by over 99.96%. All 48 paired primary rate changes stayed below 0.054%. This result isolates a source effect. It leaves the r32 residual and aperture disagreement open. See the [source protocol](source-si30-protocol.json) and [clock test](clock-si30-protocol.json).

## Replay

Use one CPU core per acquisition with GPU visibility disabled, the registered serial PyMeep 1.35.0 double-precision library, NumPy 2.4.6 and SciPy 1.17.1. Begin in a fresh output directory. The historical 16- and 20-cell acquisitions must be present at the paths checked in `scripts.poles_si30`.

```sh
out=$(mktemp -d)
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 1 python -m scripts.flux_si30 "$out" 8 --bus
for r in 24 32
do
  taskset -c 1 python -m scripts.flux_si30 "$out" "$r"
  taskset -c 1 python -m scripts.flux_si30 "$out" "$r" --bus
done
python -m scripts.review_flux_si30 "$out" "$out/flux.gz" "$out/detail.gz"
python -m scripts.condition_si30 "$out/sensitivity.gz" --root "$out"
python -m scripts.budget_si30 "$out" "$out/flux.gz" "$out/detail.gz" "$out/budget.gz" "$out/terms.gz"
python -m scripts.review_flux_si30 "$out" "$out/offset.gz" "$out/offset-detail.gz" --offset-from "$out/flux.gz"
```

Acquisition receipts include runtime and restart history. Our isolated 24-cell acquisition resumed from step 7680 after an external termination. Use `--resume` with a matching complete checkpoint to continue interrupted runs. Keep all channels and failures when comparing a repeat.
