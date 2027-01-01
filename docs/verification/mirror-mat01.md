# Which mirror layer count is supported?

[Diksha et al., Coatings 15, 1465 (2025)](https://www.mdpi.com/2079-6412/15/12/1465/pdf#page=8) predict the optical performance of two mirrors at 1550 nm. Their end mirror requires about 5 parts per million (ppm) transmission. The input mirror requires reflectance near 99.4%. Using Table 2 and §4.1 we reproduce the end mirror with **12 pairs**. The input mirror with **8 pairs** is feasible under the later constraints but does not give the closest reflectance. These are calculated designs. No completed mirror was measured here.

## Assumptions and observations

We assumed normal incidence from vacuum, isotropic layers, no scattering and a semi-infinite crystalline silicon substrate of index 3.45. Section 4 uses this substrate and names Tfcalc. The incidence and transfer formula are unspecified. Each pair starts at the illuminated side with amorphous silicon (n=3.39, κ=12.2 ppm) followed by silicon nitride (2.01, 6.54 ppm). The thermal treatment was 400 °C. The a-Si index came from a separate coating deposited at 400 °C. Table 2 combines measurements and literature values. With exp(−iωt) and index n+iκ, set each thickness to 1550/(4n) nm.

| Pairs | Reflected % | Transmitted ppm | Absorbed ppm |
| ---: | ---: | ---: | ---: |
| 5 | 99.377783 | 6206.455 | 15.714 |
| 6 | 99.779792 | 2186.312 | 15.770 |
| 8 | 99.971374 | 270.467 | 15.797 |
| 11 | 99.997245 | 11.753 | 15.800 |
| 12 | 99.998007 | 4.132 | 15.801 |

Of 1–16 pairs, five give the closest reflectance to 99.4%. Figure 3 and §4.3 later introduce R > 99.4% and input T < 4000 ppm. Under those constraints six give the closest reflectance. Repeating with the printed 114 and 193 nm thicknesses preserves all selections. The 8- and 12-pair absorptions both round to 16 ppm. For the end mirror a-Si contributes 10.286 ppm and nitride 5.514 ppm.

Illumination through the substrate with the stack reversed preserves transmission by reciprocity. Absorption at 12 pairs rises to 30.413 ppm. Reversing **only** layer order or **only** the two port indices yields eight as the closest input count. Each predicts 49.175 ppm transmitted at 12 pairs and requires 15 pairs at the end. These hypothetical orientations fail to explain both mirrors.

## Independent checks

The [plan](mirror-mat01-plan.json) compares transfer matrices to a direct solve for tangential electric and magnetic fields. Sixteen-point Gauss–Legendre integration of dielectric heating in each layer checks the residual 1−R−T. In the lossless limit the app's CPU periodic solver uses uniform layers, both polarisations, a 200 nm period and orders −1 to +1. Only order zero propagates. The reference planes are the two exterior coating faces. TM magnetic amplitudes convert to electric via −r and t times the incident-to-exit index ratio. At exact lossless quarter waves the incident admittance seen looking into P high-first pairs is Y=n_sub (n_high/n_low)^(2P), so R=[(1−Y)/(1+Y)]² from vacuum. All comparisons over 128 stacks agree within 4.67×10⁻¹⁵ against a 10⁻¹⁰ limit. The app control tests lossless optics only.

### Printing uncertainty

We allowed each index, extinction and thickness to vary independently by half the last printed digit and extended the thickness ranges to include exact quarters. These variations describe rounding. They do not model process yield. For each layer let Z=n+iκ and phase δ=2πZd/1550. With unit transmitted electric field, propagate the pair (E,H) from the rear, with H in vacuum admittance units. Each step has diagonal cos δ and off-diagonal entries −i sin δ divided and multiplied by Z, respectively. The [exact rational inequalities](../../scripts/mirror_mat01.py) use |δ−π/2| ≤ 0.015 and power-series bounds on both functions. Applying the triangle inequality to each pair and integrating an upper envelope of the volumetric loss gives

| Pairs | R interval in % (rounded outwards) | T interval in ppm |
| ---: | ---: | ---: |
| 5 | 99.2903–99.4478 | 5522–7053 |
| 6 | 99.7455–99.8075 | 1925–2501 |
| 8 | 99.9639–99.9767 | 233–316 |

For any target between 99.35% and 99.45%, six beat eight even with the later constraints. The first 12-pair transmission bound reached **5.023933 ppm**, leaving the 5 ppm ceiling unresolved. The [follow-up](mirror-mat01-passive.json) propagates bounds one layer at a time. Passivity implies Re(E H*) ≥ n_sub at the entrance. Thus T=4 n_sub/|E+H|² ≤ 4 n_sub/(|H|²+2 n_sub). This gives **4.897040 ppm** as an upper bound. Eleven pairs transmit at least 9.835 ppm. Thirteen or more up to 16 transmit at most 1.740 ppm, compared to at least 3.422 ppm for twelve.

## Replay

Use NumPy 2.4.6 and the API environment on one CPU. The [receipt](mirror-mat01.json.gz) stores R, T, A and each constituent's loss as fractions of incident power, plus the first bounds scaled by 10¹². Decision rules follow the order of unchanged stack, reversed layers, exchanged ports and both changes. The second check reads the published receipt by byte identity. The original periodic scattering module SHA-256 was `820e74f1bc00ef24cecf8af57d1fd0f0ba8195c33f038f493a7a8abfff6983f5`.

```sh
export PYTHONPATH=src:tests:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -m unittest test_mirror_mat01 test_passive_mirror_mat01
python -m scripts.mirror_mat01 replay.json.gz
python -m scripts.passive_mirror_mat01 docs/verification/mirror-mat01.json.gz
```
