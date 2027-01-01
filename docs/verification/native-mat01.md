# Is the second line contaminating the power comparison?

A fitted decay rate belongs to one oscillation. The [signed power measurement](clearance-mat01.md) includes everything in the cavity. To test whether that distinction matters, we projected the **entire native Meep state** of the passive ring onto both fitted lines and a constant. Retaining the lower line changes aperture increments by at most 0.016%. For every aperture and estimator family, **0/48** corrections account for 80% of the signed gap between the pole and detector increments. Three original increments are unavailable.

## Reconstructing signed powers

The [plan](native-mat01-plan.json) uses passive times 80, 90 and 100 µm/c plus offsets of 0, 0.375, 0.75 and 1.125. All twelve states fall inside every fitting window. Each reproduces its original row exactly. We also evaluated all 66 pair sums. For any energy or signed flux detector F, these source-free linear simulations give a bilinear form for the two field states u and v,

    B(u,v) = [F(u+v) − F(u) − F(v)]/2.

This evaluates any real combination of states using native staggered fields and synchronised magnetic samples. An initial 8-cell/µm test missed the independent signed-combination check by 1.974 × 10⁻⁴ against 10⁻¹⁰ allowed. With a fresh simulation per load, all 13 HDF5 array sets matched the failed case. The signed combination now agrees within 4.96 × 10⁻¹⁴ relative L2 across the quadratic channels.

To isolate the effect of reusing a simulation, we also loaded only the twelve unmodified isolated states at 8 cells/µm. Fresh instances reproduce all 12 rows. One instance reused in time order, in reverse, or even for the same state twelve times, reproduces **1/12** in each test. Only powers touching the absorbing layer change. This observation concerns this serial PyMeep 1.35.0 setup. The final runs use a fresh instance for every load.

## What can be predicted?

Each line supplies exponentially damped cosine and sine basis functions. For each window, receiver set and estimator we fitted the coefficients from the twelve states. We reconstructed each of the 45 channels over 801 fitting clocks and 160 disjoint adjacent clocks. For the last window we predicted the preceding clocks. All checks share trajectories. The offset variant fits a constant when estimating the poles. Both reconstructions include a constant.

At 24 cells/µm each estimator family passes the 5% relative L2 waveform forecast gate in 48/48 cases. At 32 cells/µm the original and offset variants pass 21/48 and 24/48. These denominators include both loads. Only the isolated east Ex receiver exceeds the tolerance where fits exist. Its held error reaches 11.133%. The loaded east receiver stays below 1.57%. The other 44 channels stay below 0.375% during fitting and prediction.

The wider aperture still fails to match every pole, with the same counts as the full field. Plane and cycle-average checks pass for all available increments. At x = 2 µm the correction itself passes the 10% mesh-stability test in 0/24 comparisons for either aperture or estimator family.

The [summary](native-mat01.json.gz) orders rate tests by the two closed surfaces, then alternating small and wide apertures at all four planes, then the wide aperture divided by expanded storage at x = 2.5 µm. The 80%, 90% and exact attribution checks use only the nine aperture estimates. A separate complex-exponential fit and direct pair sums recover rates to 1.57 × 10⁻¹⁷ c/µm. None of these tests establishes a coupling constant. The [three-line test](third-mat01.md) checks whether the east error persists with another frequency.

Use the [clearance setup](clearance-mat01.md#replay) and the native checkpoint for each load at passive time 80 on both fine meshes. Allow 8.12 GB in D for 13 native HDF5 records in each of the six acquisitions. The largest acquisition takes 2.79 GB. Running each load at r = 8 first verifies the controls.

```sh
for r in 8 24 32; do for b in isolated loaded; do
  "$MP" -m scripts.native_mat01 "$C" "$D" "$r" "$b"
done; done
"$PY" -m scripts.review_native_mat01 "$C" "$D" rows.gz native.gz
```
