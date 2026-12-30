# Coupler phase at fixed cuts

The [registered test](../../scripts/bend30_cuts.py) keeps the original 19 µm planes and 0.12 rad limit. For 20 to 24 cells/µm all six parity shifts depart from straight propagation. Signed residuals in rad across three wavelengths and separate Ey and Hz samples follow.

|Region|Upper + lower|Upper − lower|
|---|---|---|
|Parallel 4 µm|0.2143 to 0.2690|0.0426 to 0.1066|
|Bends 12 µm|0.0567 to 0.1313|0.0271 to 0.0893|

The remaining 3 µm contribute at most 0.0429 rad in magnitude. Bends alone miss six of twelve cases, parallel sections alone miss one. Bends alone pass for 16 to 24 but fail for 16 to 20.

Repeating the first 9.5 µm predicts all 36 full parity changes within 0.0373 rad. Endpoints were known. Local fields can contain reflected and radiated waves. This phase accounting leaves all raw discrepancies intact. Replay the [receipt](circuit-bend30-cuts.json.gz) using `python -m scripts.review_bend30_cuts check` with native CPU data.
