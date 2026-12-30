# An emission factor changes the silicon comparison

The [Jellison and Joshi chapter](https://doi.org/10.1007/978-3-319-75377-5_8) (2018, online 2019) describes transmission through 40–240 µm silicon samples on p. 223. [ORNL](https://www.ornl.gov/publication/crystalline-silicon-solar-cells) describes the fit to those measurements. The author overlap with Jellison 1992 does not establish a common specimen.

**We cannot qualify the fit as a new experimental reference.** On pp. 210–211, Eqs. 8.10b and d in the [indexed text](https://ndl.ethernet.edu.et/bitstream/123456789/73331/1/304.pdf) weight phonon emission by 1 − N, where N is the Bose occupation. The institutional download now requests login, so we could not independently verify the page image. Extraction or typesetting could explain the sign.

## A numerical check at 295 K

The [registered calculation](indirect-si30-protocol.json) gives 28.76–29.98% lower extinction than Schinke over 740–840 nm. None of 60 comparisons meets both original tolerances (absolute 0.0005 and relative 15%). At every wavelength 64 of the 128 joint parameter error corners have a negative transverse emission term. The table's central parameters have no negative term. Section 8.4 describes 1–2% agreement with Schinke.

[Noffsinger et al., p. 2](https://arxiv.org/pdf/1202.3454#page=2) use 1 + N for emission. Holding every parameter fixed, this [separate diagnostic](indirect-si30-sign.json) gives 0.43–1.85% lower extinction than Schinke. Agreement with the authors' summary is a consistency check. We lack their original analysis and raw data.

| Frozen predictor | Central passes, plus sign | 810 and 830 nm |
|---|---:|---|
| Schinke | 11/11 | Both pass |
| Wang | 11/11 | Both pass |
| Schinke passive fit | 5/5 | Both pass |
| Jellison 1992 | 3/11 | Both fail |
| Jellison passive fit | 3/11 | Both fail |
| Franta at 295 K | 5/11 | Both fail |

These same decisions at 810 and 830 hold at every tested corner. No confidence level or coverage of the intervening parameter space follows. Each fit uses its source table. The [transmission study](transmission-si30.md) covers the Jellison oxide anchor range of 765–805 nm and Wang's uncertain wafer at 830 nm. No temperature correction was applied to Jellison's room-temperature data. The [Franta value](franta-si30.md) interpolates two temperatures.

## Replay

With the same local inputs as those two studies, transcribe Table 8.2 in order as seven ASCII lines in `datasets/si30/indirect/parameters.txt`. Separate each value and error by one space, retaining printed zeros and LF endings. The input hash is mandatory. No table is redistributed. An initial bytes-to-decimal error stopped before scoring. Decoding ASCII fixed the loader.

```sh
.venv/bin/python -m scripts.indirect_si30 "$(mktemp -d)/scores.gz"
.venv/bin/python -m unittest discover -s tests -p test_indirect_si30.py
```

The [receipt](indirect-si30.json.gz) lists central pass and corner count in increasing wavelength order, at 10 nm intervals starting at 740 nm (800 for the Schinke fit). We used the stated Boltzmann constant, exact SI photon energies, and independently checked occupation algebra and conversion from inverse centimetres to dimensionless k for all 2,838 cases.
