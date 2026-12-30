# Which layer counts can meet the joint process target?

[Registered limits](four-si30-protocol.json) · [Integer covers](four-si30.json.gz)

**No layer count reaches the target within this design class** on the original [256 wavelengths](shape-si30-protocol.json). One layer misses the normal mean. With four layers every nominal pass fails too often under shared noise alone. Earlier exclusions cover [two](class-si30.md) and [three](cylinder-si30.md). Five layers already need more than 363 nm under the required individual margins, exceeding the 350 nm total. These conclusions concern the specified margins and noise assumptions. They do not predict fabrication yield.

The test uses synthetic, lossless, nondispersive layers in air on a substrate of index 3.48. Normal and oblique training means must pass before testing yield. Both process laws must succeed for at least 98% of draws in the population. A finite Wilson test may behave differently.

## One and four layers

For one layer the complex field mismatch is

    F = (1−3.48) cos δ + i(n−3.48/n) sin δ,    δ = 2πnd/λ.

The transfer identity R = |F|²/(|F|²+4×3.48) gives lower bounds over boxes in index n and thickness d. We included the full 60–320 nm range.

Four layers have a nominal thickness budget of 350−3.5√160 nm under the original shared-noise margin. Subtracting three lower bounds from the rounded outer cap leaves at most 87.872 nm per layer. The [three-layer projection argument](cylinder-si30.md) extends by expanding all 16 products of sines and cosines. For a projected gradient g and unit axis e the squared transverse norm is the sum over i<j of (gᵢeⱼ−gⱼeᵢ)².

For four independent standard normals the transverse radius follows a chi distribution with three degrees of freedom. At r=2.1 the ball probability is 1−2[Q(r)+rφ(r)], with Q the normal upper tail and φ the density. The Mills bound Q(r)≤φ(r)/r gives the following conservative cylinder probability.

    (0.065 × 1.9/4.61 − 0.001/3.5) × [1 − 2×0.045×(2.1+1/2.1)] > 0.02035

Both passes left zero unresolved boxes. Each visited 375 single-layer boxes, then 10,881,910 and 10,881,890 four-layer boxes respectively. Leaf counts follow unresolved, thickness, normal, oblique, long and short TE cylinders, then weighted combinations. All 4096 independent matrix checks passed per run. At 4053 points the projected inequality alone certified failure across the entire cylinder.

## Reproduction

Use GCC 13.3, Python 3.11 and NumPy 2.4.6. The driver extracts the pinned integer arithmetic into a local header. It runs the reciprocal and direct divisions at 36 and 40 bits, respectively, with checked narrowing and UBSan. Reuse D to resume after a complete prefix.

```sh
D=$(mktemp -d)
python -m scripts.four_si30 "$D" "$D/results.gz"
python -m unittest discover -s tests -p test_four_si30.py
```
