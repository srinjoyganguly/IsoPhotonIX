# Can two synthetic layers meet both yield requirements?

No. In the [registered domain](class-si30-protocol.json), every nominally passing design fails under at least one Gaussian thickness law with probability above 2%. The argument includes both layer orders and thinner margins than the design search. It says nothing about three layers, measured process distributions or the possibility of a lucky finite sample.

## Failure certificate

At normal incidence or 45°, write u = √(n²−sin²θ) and use admittance u for TE or n²/u for TM. Starting from unit transmitted electric field in the substrate, propagate the tangential E and H back to air. Put F = |Y₀E−H|². Power conservation gives R = F/(F+4Y₀Y₃). Thus a strictly positive F−4Y₀Y₃/49 violates R ≤ 0.02.

At one of the two extreme validation wavelengths, prove F convex in both thicknesses together inside ±3.5 marginal standard deviations. Check both diagonals and determinant of its Hessian in optical phases, which are linear in thickness. A violating point within two standard Gaussian units gives a violating tangent half-space inside that box. For zero gradient the whole box fails. By the normal Mills bounds and union bound, the failing mass is at least

    2 φ(2)/5 − 4 φ(3.5)/3.5 ≈ 0.020599

where φ is standard normal density. Shared perturbations in nm are √11 U ± √2 V for independent standard normals U,V. Independent perturbations are √13 times U,V.

[Both covers](class-si30.json.gz) visited 1,293,168 boxes and left zero unresolved. Leaf counts start with unresolved, thickness, normal and oblique exclusions. Remaining counts pair shared and independent failures for TE45, TM45 and normal reflection, each long wavelength first. Floating proposals are verified with integer intervals. Independent characteristic matrices checked power and curvature on 4,096 cases by exact second-harmonic phase shifts.

The [prior two-layer choice](shape-si30-design.json.gz) passed both nominal means. On [512 fresh wavelengths](class-si30-validation.json.gz), 7,719 and 7,742 of 8,192 draws passed jointly, shared then independent. Wilson lower limits of 93.70% and 93.99% missed 98%.

## Replay with GCC 13.3, Python 3.11 and NumPy

```sh
d=$(mktemp -d)
src=scripts/class_si30.cpp
for b in 36 40; do
  g++ -std=c++20 -O3 -DBITS=$b "$src" -o "$d/c$b"
  sha256sum "$d/c$b" "$src" > "$d/c$b.txt"
  "$d/c$b" 0 256 64 300000000 > "$d/c$b.log"
done
python -m scripts.class_si30 "$d" "$d/cover.gz"
python -m scripts.score_class_si30 "$d/fresh.gz"
```

For the recorded 40-bit replay replace `-O3` with `-O2 -fsanitize=undefined -fno-sanitize-recover=all`.
