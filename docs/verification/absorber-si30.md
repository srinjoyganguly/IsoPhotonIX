# Moving the absorber outside the isolated ring

The [corrected cylinder](sector-si30.md) assigns the centre frequency to azimuthal order 13. Could its absorber affect the decay rate? For a scalar cylindrical harmonic in uniform cladding the coefficient of the field in the radial equation is

\[
(2\pi n f)^2-k_z^2-m^2/r^2.
\]

Here f is in cycles/µm and the axial wave number is in radians/µm. At n = 1.44 and f = 0.64454, the sign changes near 2.23 µm for m = 13 and zero axial wave number. A nonzero real axial wave number moves that radius outward, with no positive region for |k_z| ≥ 2πnf. A vector field with finite vertical extent need not follow one scalar harmonic. This estimate motivates the [test](absorber-si30-protocol.json).

## Result

Changing the radial onset from 2 to the registered 4 µm brings **108/108 centre rate comparisons** at 32 cells/µm within 10% of the six Cartesian estimates, up from 0/108. All 18 pole estimates move closer to the Cartesian median of about 154.1 × 10⁻⁶ c/µm. Frequency passes remain 108/108.

For example, fit the slope of log energy over 40–140 µm/c after the pulse. Its negative gives these rates at 32 cells/µm, in 10⁻⁶ c/µm.

| Radial onset (µm) | 2 | 2.125 | 2.25 | 2.5 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rate | 193.41 | 217.83 | 196.15 | 154.92 | 166.40 | 158.69 | 162.02 |

The shift is nonmonotonic. Doubling radial thickness at fixed onset 2 µm gives 183.48 and doubling axial clearance alone gives 193.41. Neither recovers the agreement there. At 4 µm each change preserves it.

Across three meshes, 18 pole estimates and three each from log energy and total signed flux per mesh, **all 72** rates at 2 µm exceed their 4 µm counterparts by 21.63–22.24% (outward rounded). The three original full traces replay exactly. All 33 stages pass local checks including held-out fields and flux balance. All 396 adjacent mesh comparisons pass for both frequency and rate. All 324 comparisons of 3 and 4 against 5 µm and width and axial controls against nominal pass both tests.

The placement effect suffices to explain the discrepancy under these tolerances. It does not establish an infinite-domain rate, assess other orders or determine bus coupling.

## Replay

Use the [serial environment](flux-si30.md) on one pinned core, with GPU hidden. H and B are the original Cartesian triplet and corrected face detail archives, respectively. Their SHA-256 checks are mandatory. Begin with an empty D. Run the pilot (16) first in each group.

```sh
for i in $(seq 0 10)
do
  for h in 16 24 32 48
  do
    python -m scripts.absorber_si30 "$D" "$i" "$h"
  done
done
python -m scripts.score_absorber_si30 "$D" "$B" "$H" "$D/check.gz"
python -m unittest discover -s tests -p test_absorber_si30.py
```

The legacy checkpoint key for a native observation also held a pilot hash. This worker separates them. A production replay from step 14,400 at 24 cells/µm matched uninterrupted samples exactly. Use `--resume` with a matching checkpoint directory.

The [receipt](absorber-si30.json.gz) lists the seven increasing radial onsets, then doubled radial thickness at 2 and 4 µm, then doubled axial onset at 2 and 4 µm. Each group is ordered by 24, 32 and 48 cells/µm. Flux entries are median radial, axial and total signed rates, each window dividing integrated outward power by integrated energy. Pairs use zero-based group numbers with the denominator second. Counts are frequency then energy rate. The local detail archive also records timing and processor.
