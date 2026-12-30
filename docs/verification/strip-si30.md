# How much does the silicon table change the power in a waveguide?

Consider an ideal straight 500 × 220 nm silicon strip in a uniform medium of index 1.44. After 10 µm, the two sets of published optical constants predict **13.30 to 13.53 percentage points** difference in transmitted power at 810 and 830 nm on the tested grids. The change comes predominantly from the extinction coefficient. This is a conditional simulation with a mode already launched, without coupling losses, facet reflections or scattering.

| Vacuum wavelength | Dominant transverse E | Schinke power | Jellison power | Smallest sampled difference over all meshes |
| ---: | :---: | ---: | ---: | ---: |
| 810 nm | y | 45.17% | 31.86% | 5.55 pp |
| 810 nm | z | 43.52% | 30.20% | 5.56 pp |
| 830 nm | y | 51.76% | 38.36% | 5.05 pp |
| 830 nm | z | 50.12% | 36.60% | 5.11 pp |

Central powers use 100 cells/µm. The last column takes the minimum of all nine pairs of reported lower, central and upper extinction values on each of four grids. [Schinke at 295 K and Jellison at room temperature](../MEASURED_MATERIALS.md) use different specimens and uncertainty conventions. The sampled minima do not certify intervening values or a confidence level.

## From optical constants to transmission

The field varies as exp(iβx − iωt). We subtract the signed lossless power rate at each real index and calculate the incremental attenuation α = 2 Im[β(k) − β(0)] in µm⁻¹, where k is the core extinction coefficient. The guided power ratio is exp(−10α). For the first row, α = 0.0794784 and 0.114371 µm⁻¹. Integrating the imaginary permittivity times squared electric field and dividing by the signed forward flux agreed with the propagation calculation to within 1.4 × 10⁻¹³ relative.

The [registered native study](strip-si30-protocol.json) used a 2.4 µm domain at 60, 80 and 100 cells/µm and a 3 µm domain at 80. All 128 solves passed the [native checks](strip-si30.json.gz). The lowest matched complex electric and magnetic field overlap exceeded 0.9995 and the largest mesh change in incremental loss was 0.152%. After seeing this difference we [exchanged only the real indices](strip-si30-cross.json) with the same extinction values. Across [128 additional simulations](strip-si30-cross.json.gz) the change in transmission from n alone stayed below 0.00265 percentage points. At either fixed n, all sampled differences from changing the source of k exceeded 5.05 percentage points.

## Independent local mode calculation

The [two-mode control](strip-si30-tidy-protocol.json) used Tidy3D 2.11.2 locally in double precision. The field overlap exceeded 0.999 on both meshes. The incremental loss difference was below 0.157%, yet [both wavelengths failed qualification](strip-si30-tidy.json.gz). The worst real-index discrepancy was 1.556% against 0.5%. The absolute lossless power rates reached 1.545 × 10⁻¹⁰ and 3.291 × 10⁻¹⁰ µm⁻¹ against 10⁻¹⁰. The external binary grids represent the silicon by areas from 0.1122 to 0.11912 µm² depending on field component and mesh, versus the physical 0.1100 µm². The [tensor and search controls](strip-si30-tensor-protocol.json) test those effects separately. The original bulk fit's 17.14% held-out error still prevents qualification at 15%.

## Separating interface placement and mode search

The [explicit tensor](strip-si30-core.json.gz) assigns the actual silicon fraction on each component grid. At both resolutions all three integrated areas are 0.1100 µm². The SDK emitted coverage warnings for permittivity and conductivity on the unbounded material region. We checked every sampled component position and the complex permittivity on the solver grid. The largest absolute permittivity difference was 6.94 × 10⁻¹⁸. This check only covers the finite mode calculation.

With the original core-index search, the maximum real-index discrepancy fell to 0.146%. Both lossless checks still failed at 2.027 and 3.052 × 10⁻¹⁰ µm⁻¹. We then [centred the search](strip-si30-pair.json.gz) on the mean of the two **native** lossless indices at each wavelength, source and mesh. Every gate passed. The worst null rate was 5.713 × 10⁻¹⁵ µm⁻¹. The transmitted power difference remained above 5.04 percentage points across the sampled pairs. The search now uses information from the comparator, and both solvers use the same effective permittivity rule. This result tests consistency under those conditions.

## Can Tidy3D find the modes on its own?

For the [independent search](strip-si30-centred-protocol.json), we averaged the two real lossless indices from the first Tidy3D pass. We kept this target at every extinction value, including a new lossless solve. All 32 cases finished before native fields were read for scoring. This removes the native starting value while keeping the common material sampling.

[Both wavelengths passed](strip-si30-centred.json.gz). The maximum index and incremental loss differences were 0.146% and 0.139%, respectively. The largest lossless rate was 6.15 × 10⁻¹⁵ µm⁻¹. An independent calculation ordered each pair by real index and found positive forward flux in all 64 sampled fields. Across 72 power differences (two wavelengths, two meshes, two modes and nine extinction pairs), the smallest was 5.049 percentage points. This checks the calculated effect of changing optical constants. It leaves the choice of optical constants for a new specimen unresolved.

## Reproduction

From the Git checkout, choose fresh paths for D, C and T. Use the CPU environment with Python 3.11, NumPy 2.4.6, SciPy 1.17.1 and Tidy3D 2.11.2.

```sh
set -e
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.strip_si30 "$D"
python -m scripts.score_strip_si30 "$D" "${D}-native.gz"
python -m scripts.cross_strip_si30 "$D" "$C" "$C/exchange.gz"
python -m scripts.tidy_strip_si30 "$T"
python -m scripts.score_tidy_strip_si30 "$T" "$D" "$T/control.gz"
for arm in core pair
do
  python -m scripts.tensor_strip_si30 "$D" "$T-$arm" "$T-$arm.gz" "$arm" --acquire
  python -m scripts.tensor_strip_si30 "$D" "$T-$arm" "$T-$arm-replay.gz" "$arm"
  cmp "$T-$arm.gz" "$T-$arm-replay.gz"
done
python -m scripts.centred_strip_si30 "$T-core" "$T-centred" "$D" "$T-centred.gz" --acquire
python -m scripts.centred_strip_si30 "$T-core" "$T-centred" "$D" "$T-centred-replay.gz"
cmp "$T-centred.gz" "$T-centred-replay.gz"
python -m unittest discover -s tests -p test_strip_si30.py
```

Each acquisition keeps signed fields and digests locally. The exchange and external comparisons require the original checkpoint identities. A rebuild on different hardware can change floating-point hashes. Compare the measurements separately in that case. The read-only loader added at `f45fc5f` changes the reviewer hash in the native report. The published scores and field hashes are unchanged.
