# Can optical nonlinearity explain the grating decay?

[Schmotz et al.](https://doi.org/10.1063/1.3499503) measured both static transmission and first-order diffraction at 488 nm. We [froze](diffraction-si30-seal.json) the static prediction before extracting Fig. 1b. The [earlier decay comparison](grating-si30.md) was already known.

**Static transfer failed.** For a bare 340 nm membrane in air, at normal incidence, both temperature interpolants of the [Franta model](franta-si30.md) predict decreasing transmission overall. Only 71 of 133 marker centres per model agree within 0.025. Peak absolute errors are 0.0835 and 0.0824. Measuring changes from the coolest point increases these to 0.10215 and 0.10075. The model comes from another specimen. Oxide, expansion and roughness are omitted.

**Conditional readout.** We simulated a sinusoidal temperature grating at 18.6 µm period using the [registered rises and checks](diffraction-si30-protocol.json). A is the transmitted +1 TE field at the exit face, normalized for power. For all eight cases and every conductivity from 109 to 163 W/(m K), direct power misses at least one available normalized Fig. 3 block by over 0.1539 against 0.05. On each linear complex-field segment we checked that power increases with thermal contrast. We integrated analytically and bounded numerator and denominator separately in 256 conductivity bins.

With a synthetic coherent reference R = 10 A(1), where 1 denotes initial contrast, the largest error at 136 W/(m K) is 0.04592 or less. Both endpoints fail throughout. This illustrates readout sensitivity. Neither reference light nor carrier contributions are established. The rising edge remains ambiguous and one shifted background is incomplete. The numerical checks pass. Physical validation remains open.

## Replay

Use Python 3.11, NumPy 2.4.6 and SciPy 1.17.1. Place [CC0 tables](https://github.com/polyanskiy/refractiveindex.info-database/tree/e6d15e364f70de1cad8a96a20f75689f2fba8b21/database/data/main/Si/nk) Franta-{350,400,450,500}K.yml in fresh directory D and Franta-300K.yml in its sibling franta. Set P to the [PDF](https://d-nb.info/1105383997/34).

```sh
set -e
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for i in 0 1; do for d in 5 25 50 75; do for m in 64 192; do
  taskset -c 1 python -m scripts.diffraction_si30 "$D" "$i" "$d" "$m"
done; done; done
python -m scripts.score_diffraction_si30 "$D" "$P" "$D/check.gz"
python -m unittest discover -s tests -p test_diffraction_si30.py
```

[Rows](diffraction-si30.json.gz) follow PCHIP then linear in increasing rise. Columns give mesh errors for field and signal, direct exclusion bound, then four direct errors, four coherent errors and four necessary lower bounds on |R/A(1)| from the individual signal inequalities with positive normalization. Each quartet uses 109, 136, 163 and the dependent estimate 108 W/(m K).
