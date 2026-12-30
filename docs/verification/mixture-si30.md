# Does combining three angular orders produce spurious growth?

The original Cartesian r32 isolated fit gave a growing side line. We tested whether superposing the three candidate orders reproduced that failure. The [registered check](mixture-si30-protocol.json) uses the centre radial probe in each [face-sampled cylindrical simulation](sector-si30.md).

For a radial source, summing orders m and −m gives a cosine at angular displacement θ. Relative to north, south reverses the radial direction as well. The east probe selects cos(mπ/2). These weights follow from symmetry without fitting the amplitudes. We summed the complex-field energies as a quadrature diagnostic. The exact three-line control fixes the frequency and log-energy slope in each separate order from 20 to 120 µm/c before fitting its two quadratures.

Both native superpositions and exact controls returned **432/432 positive rate comparisons within 10%** of the separate estimates. All 432 frequencies for each passed the 1% check. Counts cover two estimators, three orders, three windows, four receiver sets, three meshes and two source cutoffs. The worst native rate discrepancy fell from 9.11% at cutoff 4 to less than 0.000405% at cutoff 6.

There was no growing estimate to remove. These mixtures omit other orders and Cartesian grid effects. They do not rule out artefacts at other amplitude ratios or identify the cause of the original growth. Single-line failures at other probe radii remain separate.

[Receipt](mixture-si30.json.gz) · Replay with the same pinned CPU environment. Use B from the corrected runs and D for the local `check.detail.gz` from the face scorer. The initial replay compared tuples with JSON arrays. Converting both to JSON values preserved exact numerical equality.

```sh
python -m scripts.mixture_si30 "$B" "$D" "$B/mix.gz" "$B/mix-detail.gz"
python -m unittest discover -s tests -p test_mixture_si30.py
```
