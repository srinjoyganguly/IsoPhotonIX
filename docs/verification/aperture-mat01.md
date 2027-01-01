# Which fields leave through the ring's bus?

The [original passive ring](flux-si30.md) loses more energy after adding the bus than the two end windows alone suggest. We repeated the loaded and isolated acquisitions at 24 and 32 cells/µm with synchronised transverse fields at x = 1.75 and 2 µm. All four sets of 1,283 × 13 historical observations match bit for bit. The [protocol](aperture-mat01-protocol.json) compares signed flux through 1.25 × 1.5 µm windows centred at y = −1.875 µm. Each rate divides the integrated two-ended flux by the time integral of stored energy in the corresponding run. We then subtract the isolated rate from the loaded rate.

## How much of the increment is consistent with the fundamental mode?

Project the simulated E and H onto a forward guide mode. Let A be the window integral of E × H_mode along +x and B the corresponding integral of E_mode × H. The signed power estimate is AB/C, with C the mode's own integral. The forward minus backward calculation gives the same value. All six independent straight-guide pulses pass their controls. A calibration at 0.64 cycles/µm corrects total sampled power for interpolation by a factor near 1.047 at 24 and 1.026 at 32.

| Cells/µm | Native x = 2 increment (c/µm) | Corrected fundamental / native | Odd Ey / sampled |
| ---: | ---: | ---: | ---: |
| 24 | 0.0015763–0.0015803 | 14.68–15.02% | 85.27–85.36% |
| 32 | 0.0015372–0.0015413 | 14.20–14.55% | 85.52–85.61% |

Ranges span all three windows and, for the fractions, both planes. The [fundamental projection](aperture-mat01.json.gz) uses 0.64. Repeating with 0.61 and 0.67 changes the estimates by at most 1.73%. On each plane the native and projected increments meet the 10% pole criterion in 0/48 cases for each estimator family. Three original fits are unavailable. The six-face increment passes 45/48 for the original fits. Including the offset gives 48/48. The [independent refits](aperture-mat01-estimator.json) changed pole increments by at most 2.97×10⁻¹¹ c/µm with identical decisions.

## Why the signed remainder cannot be called radiation

Reflection about the guide centre splits the sampled fields into even and odd Ey. These signed parts reconstruct power within 1.50×10⁻¹⁶ relative L2. The odd increment changes by up to 3.15% between planes and 1.61% across grids. The fundamental estimate and odd fraction use different power denominators. Neither is a modal probability.

[Independent MPB calculations](parity-mat01-plan.json) support a second branch in both larger boxes at all three frequencies. The [odd launch](odd-mat01-plan.json) through the original small window fails at 0.61 on both meshes. Its effective indices 1.3883 and 1.3931 lie below the cladding index 1.44. The other four pass. The [full results](parity-mat01.json.gz) include signed values without clipping. An initial local control missed the 0.125 time step in pulse integrals. After restoring it, double-precision subtraction of nearly equal powers missed one weak component by 1.274×10⁻¹⁴. Accumulating these differences in extended precision verifies 468 power integrals against the direct decomposition at the unchanged 10⁻¹⁴ absolute plus 10⁻¹¹ relative tolerance.

## Forecasting the weak spectral line

We [fitted](leak-mat01-plan.json) each loaded transverse field with a constant and two damped lines fixed by the three original receivers. In each window the fit uses 801 samples and predicts 160 adjacent disjoint samples. The last forecast runs backwards. These are temporal checks within the same trajectories. All 96 combinations of two meshes, three windows, two estimators, two planes, two symmetries and E or H pass the 5% forecast gate. Maximum relative error falls from 27.43% at fixed frequencies to 0.151%. Removing estimated lower-line leakage reduces the fixed upper phasor by at least half in only 66/96 cases.

The [profile comparison](leak-mat01.json.gz) supports the lower odd line in 12/12 fits. At the upper odd line the squared overlap exceeds 0.988 but magnetic phase errors of 0.0727–0.0896 rad over 0.25 µm exceed the 0.05 rad limit in every fit. Neither even line passes the combined profile test in any fit. Good temporal prediction alone cannot assign these fields to a particular mode. Bus coupling remains unresolved.

## Replay

Use the [original flux inputs](flux-si30.md) and the pinned historical data under `datasets/si30/flux` plus `datasets/si30/{flux,offset}-detail-main.json.gz`. These local inputs are required for full replay and are absent from a clean checkout. For the [new acquisition](../../scripts/aperture_mat01.py), set `MP` to serial PyMeep 1.35.0 double with the registered libraries and `PY` to Python with NumPy 2.4.6 and SciPy 1.17.1. Use new directories A and O. Each process needs a single CPU, hidden GPU and one thread for BLAS, MKL and OpenMP.

```sh
export PYTHONPATH=src:tests:. CUDA_VISIBLE_DEVICES='' UCX_TLS=self
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir "$A" "$O"
"$MP" -m scripts.basis_mat01 "$A" 8
for c in loaded g64; do "$MP" -m scripts.aperture_mat01 "$A" 8 "$c"; done
"$MP" -m scripts.odd_mat01 "$O" 8 g64
for r in 24 32; do
  "$MP" -m scripts.basis_mat01 "$A" "$r"
  for c in isolated loaded g64 g61 g67; do "$MP" -m scripts.aperture_mat01 "$A" "$r" "$c"; done
  for c in g64 g61 g67; do "$MP" -m scripts.odd_mat01 "$O" "$r" "$c"; done
done
for j in $(seq -1 35); do "$MP" -m scripts.lead_mat01 "$A" "$j"; done
"$PY" -m scripts.review_aperture_mat01 "$A" projection.gz
"$PY" -m scripts.parity_mat01 "$A" "$O" parity.gz
"$PY" -m scripts.leak_mat01 "$A" parity.gz leakage.gz
```

The loaded 24-cell replay resumed from step 7680 after an external termination. Its checkpoints are retained. New run receipts include timing and restart history. The independent [finite-window](tails-mat01-plan.json) and [larger-domain](clearance-mat01-plan.json) tests retain the earlier failures.
