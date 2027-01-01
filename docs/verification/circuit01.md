# Changing the parallel length in a pair of bent couplers

The [registered transfer law](circuit01-protocol.json) failed all 48 signed transmission tests. Only 15 powers met the 0.035 limit. This matters for layout changes because a model calibrated at 2 µm could appear to work at one length while predicting the wrong amplitude at another. The through coefficients are complex electric amplitudes in a signed unit-power basis. The launch was always right upper. Each circuit had two equal interaction lengths, two 500 × 250 nm silicon rails on a 624 nm pitch in the parallel region, lossless indices 3.48 and 1.45 and fixed planes at ±9.5 µm. These are simulations.

## Measured length changes

[Eight new CPU Meep runs](circuit01.json.gz) use 16, 20, 24 and 28 cells/µm and lengths of 1 and 3 µm per coupler. At 1599.59, 1550 and 1503.39 nm the [frozen predictions](circuit01-prediction.json.gz) use only the original 2 µm geometry and separately acquired Bloch and straight references. B and C denote bar and cross. The forecast multiplies each parity B ± C by exp(i 2 (L − 2) (β± − βlead)) with β in rad/µm. The largest absolute power, complex and strong phase errors were 0.20935, 0.14785 and 0.40470 rad respectively, rounded up. Holding the mean phase fixed or leaving the original transmissions unchanged passed just 3/48 signed tests each.

The discrepancy survives the following checks.

* Direct polygon coverage reproduced all 6,233,616 staggered interface samples exactly. Bulk inverse-permittivity discrepancies were below 6.45 × 10⁻⁹. An initial inverse translation failed on 68 samples at 20 cells/µm due to 5.56 × 10⁻¹⁷ or smaller differences. The [lossless central splice](circuit01-splice.txt) retains each distinct whole slice and checks exact reversal.
* Reintegrating the same fields with the straight incident mode by mutual flux agreed with MPB on all 48 power and phase changes within 0.00845 and 0.00541 rad. This checks projection, with shared fields. The 480 local Ey/Hz phase comparisons and all 96 endpoint comparisons pass. Repeating only the first half misses 8/96 local phases.
* Raw mesh comparisons across all twelve length and mesh pairs pass 1/72 signed through tests. At 24 versus 28, 10/12 powers and 0/12 signed throughs pass. There is no raw phase convergence here.

The [additional-mode test](circuit01-beat.txt) calibrated on L = 1 and 2. At 16 cells/µm it was exploratory. At 20, 24 and 28 the [predicted extra even mode](circuit01-beat.json.gz) passed 2/18 signed L = 3 transmissions and none of nine joint through and parity tests. The fixed −π rad/µm control passed 11/18 signed and two joint tests. The one-cell periodic reference had 16, 20, 22 or 24 distinct diagonal samples relative to the bent device. Substituting those sampled periodic tensors into the independent fixed-frequency solver recovers its Bloch phases within 0.000106 rad over 19 µm. This accounts for the failed 0.13876 rad coarse odd-mode reference check. All device forecasts retain their original inputs.

## Reproduction

Run at the repository root with the CPU Meep 1.35 environment, NumPy 2.4.6 and SciPy 1.17.1. Export a single CPU affinity, empty CUDA visibility, JAX CPU, and one thread for OpenMP, OpenBLAS and MKL. Retain the existing local bend30, junction, incident and opposite-launch field archives. SHA checks require those records. The compact reports ship the numerical comparisons. Full precision fields and rolling histories are local. The acquisition commands below are for a fresh output tree with those parent datasets. Never replace an existing receipt. For the original local archive, run only `python -m scripts.review_bend01 check` and `python -m scripts.review_beat_bend01 check`. A new acquisition has new timing and resource hashes.

```bash
python -m scripts.review_beat_bend01 prepare
python - <<'PY'
from scripts.bend01 import acquire
try:
    acquire(16, 1)
except ValueError as error:
    if not str(error).startswith("Four-port increment bound "):
        raise
    print(error)
PY
for m in 16 20 24 28
do
  for L in 1 3
  do
    if [ "$m" -ge 24 ]
    then python -m scripts.clock16_bend01 "$m" "$L"
    elif [ "$m-$L" = 20-3 ]
    then python -m scripts.splice_bend01 run 20
    else python -m scripts.clock_bend01 "$m" "$L"
    fi
    for mode in acquire replay
    do
      if [ "$L" = 3 ] && [ "$m" != 16 ]
      then python -m scripts.splice_bend01 "$mode" "$m"
      else python -m scripts.review_bend01 "$mode" "$m" "$L"
      fi
    done
    if [ "$L" = 1 ]
    then python -m scripts.review_beat_bend01 forecast "$m"
    fi
  done
  python -m scripts.periodic_bend01 "$m"
done
python - <<'PY'
from scripts import review_bend01 as run, review_beat_bend01 as beat
print(run.report(run.b.MESHES))
print(beat.analysis(run.b.MESHES))
PY
```

The first 16-cell/µm pilot reached its aggregate settling rule at 176 µm/c, but its conservative four-port bound was 0.00602 against 0.002. The separate [joint clock](circuit01-clock.txt) resumed at 128 µm/c. It reproduced all 52 arrays at the old stop, still exceeded the four-port threshold and qualified at 216 µm/c. One early bytewise review failed. Two subsequent replays matched the stored digest. Two interrupted 20-cell/µm jobs resumed from verified states. All 26 and 15 prefix samples respectively matched, including six and three recomputed samples. Their cause is unknown. A shell error after completing the second review was separately rechecked. The [shorter restart interval](circuit01-clock16.txt) preserves both settling rules. Across the eight accepted time windows the worst terminal four-port increment was 0.001808.
