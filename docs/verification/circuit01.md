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

## Which propagation constants can the circuit use?

The [fixed-frequency experiment](circuit01-conforming-protocol.json) tests precisely aligned silicon interfaces. It includes 435 full-vector Yee solves and 72 independent second-order triangular finite-element solves. Both methods use continuous axial propagation. In the [original comparison](circuit01-conforming.json.gz), all 3,504 unwrapped 19 µm phase differences meet 0.12 rad. The largest errors are 0.03908 rad against finite elements, 0.01135 rad across adjacent refinements and below 6 × 10⁻¹² rad across box, offset span and quarter-offset controls. The result is specific to meshes that move with the interfaces.

A stable propagation constant can still have a poor reconstructed electric field. The original full-curl residual exceeded 10⁻⁸ at 184 stages, reaching 5.36 × 10⁻⁸. Recovering the longitudinal field from [discrete Gauss law](circuit01-gauss.txt) left eight failures, as high as 1.75 × 10⁻⁸. After seeing two nominal failures we registered [one inverse iteration on either side of each unchanged propagation constant](circuit01-residual.txt). Both shifted solves pass on the eight misses and three homogeneous checks. The largest refined residual is 1.88 × 10⁻¹¹, with relative field changes below 5.19 × 10⁻¹². The [separate refined check](circuit01-residual.json.gz) preserves the original failed checks and uses the same 10⁻⁸ tolerance.

For an ideal matched 4 µm pair at 1550 nm, the cross powers from the two modal phase rates are as follows. Width changes are synthetic. Pitch stays at 624 nm.

| Width / gap (nm) | Finest Yee | Finest finite elements |
|---|---:|---:|
| 500 / 124 | 0.082302 | 0.082199 |
| 477 / 147 | 0.074987 | 0.074891 |
| 523 / 101 | 0.096413 | 0.096293 |

Substituting either solver's nominal rates into the original length prediction passes only 4/48 signed and 14/48 power tests. Correct straight modes leave the transfer failure unresolved.

Use the existing FEMwell 0.1.12 and scikit-fem 12.0.2 validation path alongside the CPU environment. Two early f7 attempts reached a virtual-address cap during allocations. The identical retry measured 1,433,604 KiB peak resident memory with a resident guard. All completed stages peaked at or below 1,442,672 KiB. To regenerate the fields, run `python -m scripts.circuit01 KEY` for y0 through y434 and f0 through f71. Run `python -m scripts.review_circuit01 rates` for the original and Gauss checks. On the retained original archives `python -m scripts.review_circuit01 check` verifies the transfer and `python -m scripts.refine_circuit01 check` independently recomputes both shifted solves and checks each retained field exactly.

## Testing the extra mode inside the two couplers

Both [dense field runs](circuit01-line.json.gz) reproduced all 52 original DFT arrays byte for byte, at 7,169 steps for 16 cells/µm and 7,041 for 20. A process interruption in the latter preserved all 18 observed settling samples. The verified restart at step 5,760 passed both original and dense settling tests. The cause of the interruption is unknown.

An extra forward and backward wave improved the even-field fit enough to reach relative complex L2 below 0.06 on all 24 withheld traces, but reduced error two-fold only on 12. It beat an equal-rank fixed-π alternative on 14. The best training-only extra rate agreed within 0.12 rad over 2.5 µm on three. Only 2/24 even and 0/24 odd comparisons met all [registered tests](circuit01-line.txt). The residual wave content cannot be assigned to that additional guided mode from these samples. Run `python -m scripts.line_bend01 acquire M` for M equal to 16 and 20 after the length runs. The retained archive replays with `python -m scripts.line_bend01 check`.

## Predicting a device from its halves

Each [half](circuit01-half.txt) extends both rails straight beyond x = 0. One measured column supplies a four-port model by assumed axial and transverse symmetry and reciprocity. Connect two 9.5 µm components at x = 0, local planes ±4.75 µm. Keep positive centre Ey and exp(+iβL−iωt).

At 16, 20 and 24 cells/µm, [equal pairs](circuit01-half.json.gz) at L = 1 and 3 pass 21/36 signed through and 36/36 return checks. L = 2 passes 12/12 each at 16 and 20. We omitted optional 24-2 for time. After a WSL restart at 20-2 we recovered step 3840. All 12 settling samples and 13 four-port samples matched. Two straight rails pass signed checks, yet cascade singular maxima at 16 and 24 reach 1.00000450 and 1.00001733 against 1.000001.

The diagnostic export uses tracked records. Valid bins indicate numerical settlement only. See comparison.json for physical failures.

```bash
python -m scripts.review_half_circuit01 export 20 1 assay
isophotonix circuit touchstone-import assay/half.s4p --basis assay/basis.json -o restored.json
isophotonix circuit solve assay/circuit.json -o solved.json
```

Replay the local fields and scikit-rf 1.8.0 interchange with `python -m scripts.review_half_circuit01 check --omit-unmeasured-24-2`. The compact, analytical and external cascade results agree within 5 × 10⁻¹⁶.

### A held-out unequal pair

For [1 µm on the right, 3 on the left](circuit01-mix.txt), [compact forecasts](circuit01-mix.json.gz) frozen before each solve pass 10/18 signed transmissions and 18/18 returns. The matched-length 2 + 2, averaged 1 + 1 and 3 + 3 amplitudes, and crossed links pass 4, 5 and 0 transmissions. The largest compact power error is 0.07220 against 0.035. The original compact model fails every mesh. All component failures stand.

Retaining the actual tangential fields on both central apertures improves prediction. [Same-index](circuit01-lorentz.txt) incident normalisation fails on every mesh. [Reflection](circuit01-xflip.txt) requires pairing ±Δx/2 sites in the unconjugated electric–magnetic product. All 90 native flux checks agree within 1.57 × 10⁻¹³.

[Bar](circuit01-lorentz.json.gz) was exploratory at 16 and held out at 20 and 24. Complex RMS fell from 0.03730 and 0.04311 to 0.002224 and 0.002864 respectively on the latter meshes. [Cross](circuit01-yflip.txt) also swaps rails, reverses y and negates Ez and Hy. Only 24 was held out for cross. Its [two throughs](circuit01-yflip.json.gz) pass 6/6 signed and 6/6 parity checks, reducing joint complex RMS from 0.04094 to 0.002694. Omitting y reflection fails all three cross checks there. No separate lower launch was available at 24.

This tests one mixed geometry on each mesh. Returns remain fixed. The overlap omits exterior fields and repeated scattering. Raw convergence and calibration remain open. Replay the local archive with scikit-rf 1.8.0 for the first command and CPU Meep for the next two.

```bash
python -m scripts.mix_circuit01 check
python -m scripts.check_lorentz_circuit01 check
python -m scripts.cross_circuit01 check
```

### Sensitivity to internal reflection

Run `python -m scripts.passive_circuit01` with the [two-mode records](two-mode-weak01.md). This post hoc check reports signed transmissions, returns and parity phases out of 84 each. In each parity let n be squared transmission norm and r the measured reflection. For a reciprocal rank-one completion along the transmitted vector, passivity puts the unknown internal scalar w in a disk centred at −n conj(r)/(1−|r|²) with radius 1−n/(1−|r|²).

The test samples real and imaginary displacements of both signs, equal or opposite between parities. Transmission is proportional to 1/(1−h w₁ w₂), where h is the squared unconjugated product of the two unit through vectors.

The centre and sampled quarter and half radii pass all gates. Eight boundary choices pass only 55–60 returns despite passing every transmission and parity. Triangle inequalities on the feedback denominator cover all transmissions and parities but only 33 returns across the full disk. The remaining 51 bounds are inconclusive. Contract the disk halfway towards −conj(r) and all bounds pass. These per-frequency floating-point estimates add 10⁻¹¹ to amplitude radii. They exclude other internal directions and do not establish broadband passivity or calibration.
