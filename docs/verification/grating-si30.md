# Does heat diffusion predict the measured grating signal?

[Schmotz et al.](https://doi.org/10.1063/1.3499503) formed a thermal grating in a 340 nm silicon membrane with a 13 ns pump and monitored first-order diffraction at 488 nm. For the 18.6 µm period of Fig. 3 we predicted the decay from the **separate steady heating experiment** in Fig. 2. The published aggregate estimates and graph descriptions were known. We [froze predictions](grating-si30-freeze.json) before extracting the waveform.

## What the detector could see

In a linear optical perturbation, the diffracted field follows temperature contrast. Power in that field alone follows its square. Interference with a strong fixed reference can instead produce a linear signal, as in [heterodyne grating measurements](https://arxiv.org/abs/1204.4735). These are limiting cases. We do not know the reference light, detector response or carrier contribution in Fig. 3.

With conductivity 136 W/(m K), the largest absolute discrepancies across nine normalized time blocks and five available timing and background combinations were **0.02848 linear** and **0.22877 squared**. The tolerance was 0.05. At 109 and 163 W/(m K), the limits of the steady estimate, the linear discrepancy reached 0.10162 and 0.05921. For every conductivity between those limits the squared response misses by at least 0.1542 somewhere. We bounded each block integral in 1024 conductivity bins before background subtraction and normalization. Using the transient series estimate of 108 W/(m K) gives discrepancies up to 0.10449 and 0.15083.

The overall check remains **unresolved**. The registered 20 ns timing condition specified a rising edge without fixing a fraction. The first 10% and 50% crossings are near 13.35 and 26.35 ns. The peak at 43.86 ns falls inside the normalization block. The plotted curve ends at 1000.18 ns, leaving the +1 ns shift of the 800–1000 ns background incomplete. No extrapolation was used.

## Model and replay

For a sinusoidal temperature mode, insulating at its maximum and fixing its node at the mean represents a quarter period. With [density](https://nvlpubs.nist.gov/nistpubs/jres/68A/jresv68An5p529_A1b.pdf) near 298 K and [heat capacity](https://janaf.nist.gov/tables/Si-002.html) and [molar mass](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7440213&Mask=2) for bulk silicon we obtain 107.13 ns from Eq. 2. All six fine numerical trajectories match the analytic decay within 0.000276 K per kelvin of initial contrast. This checks a uniform through-thickness thermal mode. Coupled optical heating remains unverified.

Use the [original PDF](https://d-nb.info/1105383997/34) locally with NumPy 2 and SciPy. Object 3 holds the solid black trace and seven time ticks. The dashed green fit is excluded. [Registration and hashes](grating-si30-protocol.json) · [Errors in linear then squared order, shifts −1, 0, +1 ns, earlier then later background](grating-si30.json.gz)

```sh
d=$(mktemp -d)
python -m scripts.grating_si30 "$d/f.json"
python -m scripts.score_grating_si30 Schmotz.pdf "$d/f.json" "$d/check.gz"
python -m unittest discover -s tests -p test_grating_si30.py
```
