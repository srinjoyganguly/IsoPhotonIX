# Continuous passive poles for measured optical constants

A continuous-pole fit can reproduce the absorption reported by one silicon table more closely than a fixed dictionary. It still misses an independent room-temperature silicon measurement. At 0.810 and 0.830 µm the published extinction coefficients differ by more than twice the allowed absolute error. A single curve cannot satisfy both tables at those two wavelengths under the registered criteria.

## Model and controls

IsoPhotonIX fits the complex relative permittivity `epsilon = (n + i k)²` for the positive-loss convention `exp(−i ωt)`. Here `n` is the refractive index and `k` is the extinction coefficient. Every candidate has a positive high-frequency permittivity and one or two damped, positive-strength Lorentz poles. Resonance and damping are in cycles per µm. The model's usable wavelength interval is the fitted band.

The continuous method searches resonance frequency and damping in bounded logarithmic coordinates. At each trial it solves for oscillator strengths and high-frequency permittivity by bounded linear least squares. The fixed dictionary supplies up to four distinct starting points per pole count. The objective uses only the training samples. Both band endpoints remain in training. Every third interior sample beginning at the second row is withheld. The final fit is evaluated at these wavelengths after its parameters are fixed. Changing the withheld measurements in a regression test changes the verdict while leaving the fitted numerical coefficients exactly unchanged.

The prescribed limits are 0.01 absolute index error, 0.0005 absolute extinction error and 15% relative extinction error when measured k exceeds 0.0001. Both fitting weights were frozen in advance. One uses the absolute error scales throughout; the other also scales the absorption residual by the relative-error criterion. The original fixed-grid outcomes and unchanged limits are included in the receipt. [Registered refinement and independent controls](verification/material-fit-refinement-protocol.json) · [Optical constants and computed results](verification/material-fit-refinement.json.gz)

## Measured interpolation and transfer

The first three rows below use the primary relative-aware weighting. Each table was fitted separately at its reported temperature. The last row uses the frozen Schinke red-band coefficients on every available in-band Jellison wavelength.

| Optical control | Maximum absolute n error | Maximum absolute k error | Maximum relative k error | Outcome |
| --- | ---: | ---: | ---: | --- |
| Schinke 295 K, 0.80–0.96 µm, own holdout | 0.002846 | 0.000180 | 8.55% | Pass |
| Green 300 K, 0.80–0.96 µm, own holdout | 0.000848 | 0.000185 | 7.60% | Pass |
| Schinke 295 K, 0.64–0.78 µm, own holdout | 0.001326 | 0.00049923 | 7.56% | Pass, 0.00000077 absolute-k margin |
| Jellison (100), room temperature, 0.80–0.84 µm, nine unused observations | 0.018255 | 0.002145 | 30.65% | All three transfer limits exceeded |

The Schinke red-band fixed-dictionary fit with relative-aware weighting reached 17.27% held-out extinction error. Moving the poles reduced it to 8.55%. With absolute weighting the same comparison moved from 16.09% to 4.81%. The disjoint shorter-wavelength band's absolute extinction error dropped from 0.00068131 to 0.00049923. All six observational fits passed the sampled passivity and in-band interpolation checks. Each touched a parameter bound. Their individual pole parameters therefore remain unqualified as material transitions. The observed one-core CPU time ranged from 0.50 to 0.76 s per fit on the qualification host. [Full coefficients, conditioning and timings](verification/material-fit-refinement.json.gz) · [Schinke et al.](https://doi.org/10.1063/1.4923379) · [Green](https://doi.org/10.1016/j.solmat.2008.06.009)

At 0.810 µm, Schinke reports k = 0.004864 and Jellison reports 0.007. At 0.830 µm the corresponding values are 0.0041235 and 0.006. The intervals meeting both the absolute and relative extinction criteria are disjoint for each pair. This post-fit check uses only identical published wavelengths. The Jellison transcription describes an n-type (100) sample measured by room-temperature ellipsometry. The reported material, temperature description, optical method and tabulated precision differ from the Schinke data. No individual contribution to the discrepancy was determined. These comparisons concern bulk optical constants; direct experimental film power, temperature dependence and fabricated-device accuracy remain unevaluated. [Jellison publication](https://www.sciencedirect.com/science/article/pii/092534679290015F) · [External observations and pinned CC0 transcription](verification/material-fit-independent-silicon.json)

## Independent numerical check

A separate forced-oscillator calculation solved two first-order complex linear equations per pole. It agreed with the analytic permittivity to 3.62 × 10⁻¹⁵. The optimizer fitted samples of this synthetic dielectric and predicted all 28 unused intermediate wavelengths with maximum absolute index and extinction errors of 2.87 × 10⁻¹¹ and 2.78 × 10⁻¹². The synthetic poles passed the local sensitivity test. This verifies the frequency, loss and coefficient conventions independently of the silicon measurements. [Independent control](verification/material-fit-refinement.json.gz)

To repeat all six observational fits, the oscillator check and the external measurement comparison locally, run the command below from the checkout with its controller environment active. Choose a new output path.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/qualify_material_refinement.py -o material-optics-results.json
```

### Can one extinction curve satisfy both measurements?

The installed command below compares exact shared wavelengths without a fit or interpolation. The reporting increments are the last printed k digits in this overlap. The command gives the source intervals admitted by the original absolute and relative k limits, their intersection, and the lowest possible worst absolute error at each wavelength. Treating rounding as a range measures sensitivity to tabulation precision. It does not estimate the experiments' measurement uncertainties.

```sh
isophotonix material compare-tables examples/material-fit/silicon-295K.json docs/verification/material-fit-independent-silicon.json --thickness-um 1 --k-step-left 0.0000001 --k-step-right 0.001
```

Even after rounding, the 810 and 830 nm samples have disjoint acceptable k intervals. At 810 nm a single predicted value must miss one measurement by at least 0.000817975. At 830 nm the lower bound is 0.000688225. Both exceed the absolute limit of 0.0005. Retuning poles cannot satisfy these pairs simultaneously. The independent nine-point fit transfer remains failed. Source-specific models should retain the sample identity, temperature and measurement provenance.

A coherent 1 µm free-standing silicon film at normal incidence illustrates the consequence. Using Schinke and Jellison separately gives predicted absorptions of 12.61% and 16.26% at 810 nm, and 5.49% and 9.22% at 830 nm. A separate four-equation boundary solve checks the thin-film flux calculation. These are source-conditioned film predictions, not measured film powers. [Feasible intervals and film powers](verification/silicon-table-feasibility.json) · [Schinke measurements](https://doi.org/10.1063/1.4923379) · [Jellison measurements](https://www.sciencedirect.com/science/article/pii/092534679290015F)
