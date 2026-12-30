# Three synthetic layers and shared thickness error

[Domain and protocol](cylinder-si30-protocol.json) · [Two covers](cylinder-si30.json.gz)

**No allowed three-layer design reaches true 98% joint yield.** With the original 3.5σ margins and both edge bands sampled, every nominal pass misses under shared noise alone. This leaves finite-sample passage, other layer counts and real fabrication open.

Both runs reached depth 40 with zero unresolved boxes in 7,737,268 and 7,732,076 visits. All 4096 independent matrix checks passed per run. Leaf counts follow unresolved, sum, normal, oblique, long and short TE cylinders, then combinations.

## Optical tests

At normal incidence or 45°, put u = √(n²−sin²θ), with Y = u for TE and n²/u for TM. Transfer a unit transmitted field and its magnetic counterpart Y₄ back to the input. Define F = Y₀E−H (a real pair) and K = 4Y₀Y₄. Conservation gives R = |F|²/(|F|²+K). Thus m·F > |m|√(K/49) in any direction m proves R > 0.02. A point failing thickness limits also fails joint yield.

## Cylinder in standard normal coordinates

Map z to errors in nm by A in the protocol. Its covariance A² has diagonal 13 and off-diagonal 9. Resolve z into an axial coordinate along unit e and an independent transverse pair. By the normal Mills bounds, φ(1.9)>0.065 and φ(3.5)<0.001, the cylinder mass is at least

    (0.065 × 1.9/4.61 − 0.001/3.5) × 0.8 > 0.021

since the transverse disk has probability 1−exp(−1.62)>0.8. At z = 1.9e take the projection p = m·F. Move first across that disk then along e. A lower bound on the cylinder is

    B = p − 1.8 sup |∇p × e| + 1.6 min(0, inf ∇p·e)

using derivatives in z over the disk then the full cylinder. The disk changes thickness i by at most 1.8√(13−(Ae)ᵢ²) nm relative to its centre.

## Combining necessary conditions

A normal pass forces ΣR ≤ 0.01, hence Σ|F|² ≤ K/99. For stacked normal fields and any direction M, C = M·F−|M|√(K/99) must be nonpositive. Combine B−|m|√(K/49), C and total thickness minus cap with nonnegative weights. A positive lower bound excludes the box. Evaluate projections at its centre and enclose changes by interval gradients over the box, keeping the projection directions and cylinder fixed.

## Replay

Subtracting two 72.619 nm lower bounds from 316.248 nm gives 171.010 nm per layer. When the direction estimate is too small, the cylinder's affine contribution stays zero. Only the normal and thickness inequalities can then exclude the box.

Use GCC 13.3, Python 3.11, NumPy 2.4.6 and two cores. Both runs check integer narrowing and use UBSan. The 36-bit run multiplies by reciprocal bounds, the 40-bit run divides endpoints directly.

```sh
d=$(mktemp -d)
python -m scripts.cylinder_si30 "$d" "$d/results.gz"
python -m unittest discover -s tests -p test_cylinder_si30.py
```
