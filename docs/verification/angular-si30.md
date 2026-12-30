# Direct angular check of the isolated Cartesian ring

The three-line fit could mix neighbouring orders. We [replayed](angular-si30-protocol.json) the same unintegrated dipole and recorded Ex and Ey at three radii. At each angle θ clockwise from north we formed Ex sin θ + Ey cos θ and took twice the angular mean against cos(13θ). We analysed the resulting real traces with the original two single-line estimators.

At 24 and 32 cells/µm the 128-angle projected energy rates span 162.07–162.65 and 152.99–154.62 × 10⁻⁶ c/µm respectively, rounded outwards. All **216/216** comparisons with the six three-line estimates per mesh pass in both ratio directions. Rates fail **36/36** comparisons with the corrected cylindrical calculation at 2 µm radial onset. At 4 µm they pass 36/36 in the [additional test](angular-si30-supplement.json) registered after the [absorber sweep](absorber-si30.md) and before angular sampling. All frequency comparisons pass.

Each replica reproduced 1,283 × 13 historical samples byte for byte. Both angular grids pass local, balance, prediction and mesh checks. Halving angular sampling changed traces by at most 0.225% in relative L2. A separate FFT using orders 12 and 14 of Ex and Ey reproduced the projection within 2 × 10⁻¹⁵. First differencing within windows preserves the rate verdict against Cartesian and 2 µm controls. This supports a boundary contribution. Neither Cartesian data reuse nor angular sampling establishes a pure eigenmode or a bus coupling rate.

Use the [serial CPU setup](flux-si30.md). F is the original flux directory, H the Cartesian triplet details, B the corrected face directory, P its detail archive, W the absorber directory, A its detail archive. D must be new.

```sh
for h in 8 24 32
do
  python -m scripts.angular_si30 "$D" "$F" "$h"
done
python -m scripts.score_angular_si30 "$D" "$F" "$H" "$B" "$P" "$W" "$A" "$D/check.gz"
```

The finer run twice exited 143. We used `--resume` with verified checkpoints at steps 15,360 and 17,920. The [receipt](angular-si30.json.gz) binds the timing and restart details, so compare numerical rows on rerun.
