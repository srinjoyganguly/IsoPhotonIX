# Integration axis reverses a coating ranking

The [previous comparison](third-si30.md) integrated the last layer analytically. At quadrature order 20 shared success appeared higher after optimisation (90.39% versus 88.03%). Reversing the lossless stack at fixed transverse wavevector preserves power reflectance by reciprocity and integrates the first layer instead. The ranking reverses (89.24% versus 90.06%), matching direct matrices (89.24% versus 90.07%) over 16 independently scrambled nets of 65,536 each.

The [audit](axis-si30-audit.json.gz) contains shape then third, last then first axis, [registered orders](axis-si30-protocol.json), success then skipped interval mass bound at nodes, shared then independent. The omitted six-sigma tails total at most 3 erfc(6/√2) < 6e−9. No adjacent pass interval contributed at sampled nodes. At order 128 first-axis estimates differ from direct means by at most 0.000071. This is an empirical check.

Both [chains](axis-si30-design.json.gz) converged to essentially the same design. On [2048 fresh wavelengths](axis-si30-validation.json.gz) all nominal means passed. Of 8192 paired trials the refined stack passed 7418 shared and 7753 independent, against 7406 and 7720 for shape and 7351 and 7630 for third. Its Wilson lower limits of 89.90% and 94.13% still miss 98%. Separate integer bounds at the previous 1024-grid endpoints alone give at least 8.15% shared and 4.34% independent failures under the assumed Gaussian laws.

Use the previous environment with one BLAS thread. Each command writes a fresh file.

```sh
d=$(mktemp -d)
python -m scripts.axis_si30 "$d/audit.gz"
python -m scripts.fit_axis_si30 "$d" "$d/design.gz"
python -m scripts.score_axis_si30 "$d/check.gz"
```
