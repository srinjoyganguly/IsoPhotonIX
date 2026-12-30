# Can the third tangent rescue a common mixture?

Retrospective after 5a3d62b. Test every fixed convex mixture of axis, diagonal and 2:1 shifts. Require ≤0.30 nm error for both meshes, all matched crops and group indices and every phase combination. Test registered shifts, then final fine extrema, then all nine fine window pairs. Eliminate diagonal weight pairwise between its lower and upper bounds. Report the remaining 2:1 interval per mesh and jointly. No weight selection or change to any earlier score.

`python -m scripts.ring_mix30 datasets` on one SciPy CPU thread. Reversed bounds mean empty.

## Results after 2bea0f7

| Shifts (joint count) | 24 cells/µm | 28 cells/µm | Both |
|---|---|---|---|
| Registered (32) | 0–0.816721 | 0–1 | 0.111457–0.816721 |
| Fine final (32) | 0–0.791401 | 0–1 | 0.123333–0.791401 |
| Fine all (288) | 0–0.789006 | 0–1 | 0.148341–0.789006 |

Extrema suffice for all windows because each test is affine. A separate linear programme using all raw indices and finite-difference peak estimates agrees within 1.59 × 10⁻⁹ in weight.

Within each unrounded joint interval, a compatible diagonal fraction exists for every 2:1 weight. This test leaves a common mixture possible. It cannot identify physical weights or explain the loaded-ring motion. The two-direction and withheld harmonic failures stand.

## Uniform angular average

Retrospective with all three tangent and both loaded spectra known. Test the simplest uniform path integral that reproduces the three tangent samples and respects square-grid symmetry. Interpolate the shift quadratically in x = cos(4θ) on axis, diagonal and 2:1 rails. At x = 1, −1, −7/25, match uniform angular moments 1, 0, 1/2. This fixes weights 39/128, 11/72, 625/1152 without using measured shifts. Require every prediction within 0.30 nm for both registered shifts, final fine peaks and all nine fine window pairs. Keep every crop, group index and translation combination. No tuning. This approximation ignores curvature, higher harmonics and coupling phase.

Run the same command after `04ac753`. Both meshes pass 16/16 at the registered bins. On fine final peaks r24 passes 12/16 and r28 passes 16/16. Across all window pairs the counts are 116/144 and 144/144. Worst errors 0.31882 and 0.23334 nm. Uniform weighting of this interpolant fails at r24.
