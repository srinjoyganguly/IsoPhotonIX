# A third silicon model changes which loss estimate agrees

At **810 and 830 nm** the Schinke passive fit meets both historical [transmission checks](transmission-si30.md) yet misses the [registered](franta-si30-protocol.json) absolute extinction tolerance against Franta at all four temperatures. At 830 nm it also misses the relative limit. The Jellison fit meets both at 810 nm and at the two higher temperatures at 830 nm. The original Jellison table misses both wavelengths. Neither fit passes every source wavelength. Jellison 765–805 nm includes oxide calibration.

[Franta et al.](https://doi.org/10.1016/j.apsusc.2017.02.021) combined ellipsometry and spectrophotometry on float-zone silicon. The author-supplied tables cite [updated procedures](https://doi.org/10.1063/1.5026195) and [Frey](https://doi.org/10.1117/12.672850) real-index data. Treat them as one external dispersion model. They supply neither direct film measurements nor uncertainty bounds to resolve the experimental conflict. File comments specify 20 °C, 25 °C and 300 K despite numeric metadata 293, 25 and 300. Both n and k increase at both wavelengths. The 295 K sensitivity uses weight 0.37 from 293.15 to 298.15 K. Linear interpolation in frequency instead of wavelength changes no decision.

## A 350 nm film in vacuum

The unchanged fits predict each complex index before reading the comparator. At normal incidence we launch an x-polarised pulse, sample interfaces by tangential cell average and refer complex reflection and transmission to the two faces. Solving four boundary equations reproduces the app's analytic amplitudes within 1e−12. A separate scalar round-trip calculation reproduced all 440 film decisions. Only the passive fits enter Meep. Franta and the single-variable substitutions use continuum solutions.

All 44 simulated bins pass against their respective analytic films, with peak DFT drift below 4.1e−12. Jellison also passes against the Franta film everywhere, narrowly at 20 °C where peak power error reaches 0.02490 against 0.025. Schinke passes the following numbers of bins out of 11.

| K | Continuum | 256 cells/µm | 320 cells/µm |
|---:|---:|---:|---:|
| 293.15 | 8 | 11 | 11 |
| 298.15 | 4 | 8 | 6 |
| 300 | 4 | 6 | 5 |
| 295 interpolated | 6 | 11 | 11 |

Numerical cancellation hides discrepancies even on both grids. At 300 K, using only Schinke's fitted n with Franta k already fails the complex-amplitude gate. Substituting only fitted k passes throughout. A bulk loss check cannot certify coherent film power.

## Reproduce

Use this study's commit, Python 3.11, NumPy 2.4.6 and CPU PyMeep 1.35.0. Place the CC0 files Franta-{20C,25C,300K}.yml from [this revision](https://github.com/polyanskiy/refractiveindex.info-database/tree/e6d15e364f70de1cad8a96a20f75689f2fba8b21/database/data/main/Si/nk) in a fresh directory D. Replay requires the exact [sealed](franta-si30-freeze.json) native bytes.

```sh
export PYTHONPATH=src:.
.venv/bin/python -m scripts.franta_si30 --root "$D" --worker .local/meep-conda/bin/python
.venv/bin/python -m scripts.score_franta_si30 --root "$D" "$D/results.gz"
.venv/bin/python -m unittest discover -s tests -p test_franta_si30.py
```

[Scores](franta-si30.json.gz) use J/S for Jellison/Schinke. Bare keys compare each mesh against its own continuum then against each other. Suffixes 0–3 follow table order. Each contains wavelength scores and frequency masks for fit, original, continuum film, n alone, k alone and each mesh against Franta. Hex failure bits in ascending order follow the protocol metric order, then maxima. Wavelength increases left to right.
