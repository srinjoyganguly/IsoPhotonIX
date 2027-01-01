# Does a third frequency recover the east field?

In the [two-line test](native-mat01.md) the isolated east Ex receiver was the only channel to miss the 5% forecast limit. We repeated the [earlier triplet fit](triplet-si30-protocol.json) on the larger domains. The line near 0.64 cycles/µm stays primary. The added branch starts at 0.61. This retrospective test uses the same 12 field states and all 45 channels.

At 32 cells/µm the worst isolated east error in the adjacent 160 clocks falls from 11.082% with the two-line offset model to 5.868%. The fraction passing across all channels rises from 0/24 to 23/24. Each column requires 24 fits per row. Errors use the relative L2 norm. Early intervals exclude their right endpoints. The final adjacent forecast runs backwards.

| Cells/µm and load | Training | Adjacent | First 10 µm/c | Next 10 µm/c | Positive rates | All local checks |
|---|---:|---:|---:|---:|---:|---:|
| 24 isolated | 24 | 24 | 24 | 23 | 24 | 23 |
| 24 loaded | 21 | 21 | 21 | 21 | 21 | 21 |
| 32 isolated | 24 | 23 | 22 | 22 | 20 | 19 |
| 32 loaded | 21 | 21 | 21 | 21 | 21 | 21 |

Omitting east gives three out-of-band matrix-pencil fits for each loaded case, with a third line above 3 cycles/µm. The corresponding isolated misses still count, including 5.005% on the second early interval at 24 cells/µm. Four in-band upper rates are negative on the finer isolated mesh. Two invalid loaded fits also contain negative out-of-band rates. These estimates do not establish physical growth.

Keeping the central branch changes signed aperture increments by at most 0.0122%. At each plane the wide aperture matches the central pole increment in 42/48 required comparisons against 0/48 for the small aperture. None meets the 80% attribution test. The central rate and frequency pass 45/48 mesh checks each, the excess rate 21/24. An independent complex-exponential calculation recovers power rates within 8.22 × 10⁻¹⁸ c/µm.

Use the [native inputs](native-mat01.md). The [counts](third-mat01.json.gz) use the same order with `fields` matching the table. Retain all [earlier gates](third-mat01-plan.json).

```sh
"$PY" -m scripts.third_mat01 "$C" "$D" details.gz summary.gz
```
