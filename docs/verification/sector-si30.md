# Three frequencies in an isolated silicon ring

The three Cartesian frequencies are consistent with consecutive azimuthal orders 12, 13 and 14 **after correcting the sampling of the top and bottom faces**. The energy decay rates still disagree. This is a diagnostic on the separate lossless-material ring. It cannot determine coupling to a bus, gain or commercial-solver accuracy.

## Separate angular orders

The [Cartesian experiment](ring-decay-protocol.json) excited an isolated ring by a local dipole. Its [three-line fit](triplet-si30-protocol.json) included a growing side estimate. For a rotationally symmetric annulus we can instead propagate each harmonic exp(i m φ) on a radial and vertical grid. [Meep cylindrical coordinates](https://meep.readthedocs.io/en/stable/Python_Tutorials/Cylindrical_Coordinates/) remove the angular grid. The opposite radial field changes sign for odd m, so the same-sign north and south Cartesian Ey implies odd m for the centre line.

We retained the annulus, materials, Gaussian band, mesh, field and energy clocks. We replaced the local pulse by an integrated radial source in each sector and replaced the Cartesian box, mirror planes and six-face monitors by the [cylindrical geometry](sector-si30-protocol.json). The outer radial absorber starts at 2 µm. No absorber is placed at the axis. We recorded three radial probes without angular nodes. The fields are complex and the rate fits use their real parts. Energy is synchronized to the electric clock.

The [first screen](sector-si30-id.json) found no matching consecutive triplet at 24 cells/µm, denoted r24. The order 13 frequency was 0.625896 cycles/µm versus 0.642143 in the Cartesian calculation. At r32 the discrepancy fell to 0.01278 cycles/µm. No order 13 comparisons passed the 1% frequency or 10% rate test there.

## What the material grid represented

At z = ±0.125 µm the Cartesian tangential permittivity halfway across a dielectric interface was 7.092. In the cylindrical block it was 12.1104, the full core value on both faces. In the interior of a face, summing tangential core fractions therefore adds one mesh step to the effective thickness. The normal field instead has two adjacent pure-material samples. Their interpolated inverse gives an effective permittivity of 3.54091.

We [replaced the sampling](faces-si30-protocol.json) with the product of radial and vertical rectangular cell fractions in the r,z plane. The physical annulus stayed fixed. This also sets the azimuthal corner value to quarter fill and omits curvature weighting inside individual cells. Before stepping, the native diagonal and off-diagonal inverse materials matched the intended fractions within 1.67 × 10⁻¹⁴ at 381, 597 and 1173 samples per mesh. Native currents and timing were unchanged. Both restart pilots were exact.

Order 13 now uniquely matches the r24 screen. At r32 all 18 centre estimates moved closer to the Cartesian median. For each order all 108 frequency comparisons passed, crossing three receiver positions, two estimators and three training windows with six full-channel Cartesian estimates. For order 13 the energy rate remained near **0.0001934 c/µm**, compared with 0.0001541 in Cartesian coordinates. All 108 rate comparisons failed.

## What still depends on the calculation

* At r24 with the original cylindrical material, moving the start of the radial absorber from 2 to 3 and 4 µm changed the order 13 log-energy rate from 6.845 to 8.594 and 8.539 × 10⁻⁵ c/µm. The axial move alone changed it by less than 0.01%. The radial effect is comparable in magnitude to the remaining discrepancy. Its effect on the corrected ring requires a separate test.
* With corrected sampling, extending the Gaussian cutoff from 4 to 6 moved the source end from 160 to 240 µm/c. We kept the same windows relative to the source end. Between adjacent meshes the number of passing rate comparisons increased from 63/108 to 108/108. All 27 longer-cutoff energy windows passed and the maximum fresh (160, 200] µm/c forecast error was below 2.36 × 10⁻⁶. Only four of nine stages met all original local tests. The other five side lines fall outside the original drive band. The short-cutoff r24 order 14 rate range includes −0.00005521 c/µm.

[Original receipt](sector-si30.json.gz) · [Face control](faces-si30.json.gz). Each stage records frequency, pole rate and log-energy rate ranges, local status, closure count and maximum relative errors for the recurrence, fit and two forecasts. Paired counts are frequency then rate. The initial reducer rejected the smaller time step. The [counter correction](sector-si30-clock.json) left all observations unchanged. A new pilot and r24 centre repeat matched all samples exactly.

## Replay

Use the CPU environment in [flux tests](flux-si30.md). Set H to the original compressed three-line details identified by SHA-256 in the sector protocol. Create fresh directories A and B for the original and corrected cylindrical data.

```sh
python -m scripts.sector_si30 "$A" 16 11
python -m scripts.faces_si30 "$B" 16 11
```

Repeat each command with mesh 24 and orders 10 through 16. For the original run the screening command below before continuing. Both experiments then use meshes 32 and 48 and orders 12 through 14. Additionally repeat the original 24/13 with each of `--case r3`, `r4`, `z`, `cut`, `dt`, `axis`. Repeat the corrected orders 12 to 14 at all three meshes with `--case cut`. Continue interrupted runs with `--resume` and a matching saved checkpoint.

```sh
python -m scripts.review_sector_si30 "$A" "$H" "$A/id.json"
python -m scripts.review_sector_si30 "$A" "$H" "$A/check.gz" --score "$A/id.json"
python -m scripts.review_faces_si30 "$B" "$H" "$A" "$B/check.gz"
python -m unittest discover -s tests -p test_sector_si30.py
```
