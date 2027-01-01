# Could extra mobile carriers reconcile the two silicon tables?

**A sum of ordinary Drude terms cannot transfer the Schinke background to all four independent Jellison central values within the application limits.** This [retrospective test](carrier-mat01-plan.json) concerns one proposed mechanism. It leaves the original 17.14% holdout failure in place.

For time dependence exp(−iωt), the [Drude polarisation](https://meep.readthedocs.io/en/latest/Materials/) adds a real conductivity σ₀/(1 + ω²τ²), where τ is the relaxation time and σ₀ the dc conductivity. Each positive term increases or stays constant with wavelength λ. Their sum must therefore do the same. Because the complex index is n + ik, the required real conductivity in S/m is 4π ε₀ c Δ(nk)/λ, with λ in metres and [SI constants](https://physics.nist.gov/cuu/pdf/all.pdf).

Use [Schinke's absorption limits](silicon-experimental-uncertainty.json) including the conditional 293–303 K range. Let background n vary independently from 3.60 to 3.75. Allow absolute errors 0.01 and 0.0005 on Jellison n and k, plus 15% relative error on k. Even the most favourable endpoints require **at least 153.682 S/m at 810 nm but at most 145.239 S/m at 840 nm**. The gap grows to 44.49 S/m at 295 K with expanded uncertainties. The 800 nm calibration point is excluded.

With [Jellison's propagated k limits](silicon-paired-error-limits.json) instead, the ordering test is inconclusive. For the [reported resistivity range](https://refractiveindex.info/?book=Si&page=Jellison&shelf=main), 1,263 of 55,000 trial pairs with a single relaxation time meet those four k intervals. None also meets the n gate. These are mathematical examples. The wafer's relaxation time is unknown. Changes in interband absorption, preparation and experimental systematics remain open.

[Results](carrier-mat01.json.gz) store the engineering test first. Exact rational comparisons agree with complex corner enumeration. All 512 simulated passive mixtures obey the bounds. A separate 60-digit audit reproduced all 48 conductivity endpoints and all three four-wavelength pass counts for n, engineering k and reported k.

```sh
PYTHONPATH=. .venv/bin/python -m scripts.carrier_mat01 fresh.gz
PYTHONPATH=tests:. .venv/bin/python -m unittest test_carrier_mat01
```
