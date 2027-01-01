# Can the printed emission term match the cited silicon measurements?

**No, across 950–1000 nm at 295 K.** This conclusion holds for the indexed minus sign, allowing every Table 8.2 parameter its full printed error. [Jellison and Joshi](https://doi.org/10.1007/978-3-319-75377-5_8), p. 223, cite Schinke [18]. Their bibliography gives [2014](https://doi.org/10.1063/1.4866916), which starts at 950 nm. Table 8.4 labels [18] as 2015. The [2015 study](https://doi.org/10.1063/1.4923379) is [19]. We therefore [tested both](emission-mat01-amendment.json) separately at 10 nm steps.

| Emission weight | Schinke | Central k bias | Within 2% | Within both engineering limits |
|---|---:|---:|---:|---:|
| 1 − N | 2014 | −29.0 to −27.4% | 0/6 | 0/6 |
| 1 + N | 2014 | −3.25 to −0.85% | 3/6 | 6/6 |
| 1 − N | 2015 | −28.5 to −27.6% | 0/6 | 0/6 |
| 1 + N | 2015 | −2.49 to −1.39% | 3/6 | 6/6 |

The 2% check tests consistency with the chapter's summary. It is stricter than the application limits here. Even the upper bounds with 1 − N are at least 17.83% and 21.89% below the respective lower expanded limits. For 1 + N each pair of intervals overlaps. Overlap alone cannot establish a common fit or joint coverage. At 740–840 nm versus 2015 the same separation and overlap patterns hold on all eleven rows.

The Bose occupation N exceeds one above 309.73 K for the central transverse energy. This threshold ranges from 292.99 to 326.48 K. At the three higher temperatures of Fig. 8.7, 1 − N would make that open channel negative. For the [physical plus sign](indirect-si30.md), all four channel weights remain positive.

Both conventions have another limitation. Setting each channel to zero at nonpositive detuning gives zero absorption beyond 1175.66 nm throughout the parameter ranges. Both tables give positive lower limits at 1180, 1190 and 1200 nm. Absolute k error still passes there, with the relative test ineligible below 0.0001.

## Evidence and replay

Page 223 points to [volume 2, pp. 322–324](https://doi.org/10.1007/978-3-319-95138-6_8). The [planned direct comparison](emission-mat01-protocol.json) remains pending because the [indexed archive](https://ndl.ethernet.edu.et/bitstream/123456789/73340/1/305.pdf) cuts off earlier and live access needs login. The authors' implementation remains unverified.

Use the [previous parameter transcript](indirect-si30.md), [ISFH archive](silicon-experimental-uncertainty-protocol.json) at `datasets/independent-silicon-observations/isfh-alpha.zip`, and [Table I](https://d-nb.info/1212249844/34) at `datasets/mat01/schinke14.txt`. For 950–1200 nm use LF rows, space-separated nm, absorption and expanded percent as printed, with lowercase e and no plus sign in the exponent. All inputs are hash checked.

```sh
.venv/bin/python -m scripts.emission_mat01 result.gz
.venv/bin/python -m unittest discover -s tests -p test_emission_mat01.py
```

We bounded each monotone factor over each parameter interval, then included all signed product extrema with 1e−10 cm⁻¹ slack. A 60-digit check agreed within 1.14e−12 cm⁻¹ and confirmed 154 central decisions. The [receipt](emission-mat01.json.gz) records fractional bias, pass (+), miss (−) and ineligible (.) in wavelength order.
