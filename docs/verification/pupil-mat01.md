# Can finite collection mimic a thermal grating decay?

Every match on the sampled grid required substantial specular light at the detector. [Schmotz et al., Fig. 3](https://doi.org/10.1063/1.3499503) used first-order detection at 488 nm. The collection transfer function is unknown. We modelled an ideal relay of the transmitted field onto a Gaussian amplitude stop, then a circular angular detector centred on order +1. The [plan](pupil-mat01-plan.json) specifies synthetic optics. We did not infer a probe diameter from a different measurement.

When the much stronger ordinary beam reaches the pupil, its interference with +1 can produce a signal linear in grating contrast. With +1 alone the signal is nearly quadratic. Our [earlier test](diffraction-si30.md) added a synthetic coherent reference. Here we retained all 77 propagating orders, repeated the calculation without the ordinary beam and with +1 only, and used the same nine normalised time blocks and all five available timing and background choices.

| Conductivity in W/(m K) | Full field passes, ordinary beam blocked fails | Same test with ≤1% leakage |
| ---: | ---: | ---: |
| 109 | 12/336 | 0/248 |
| 136 | 32/336 | 0/248 |
| 163 | 0/336 | 0/248 |
| 108, dependent estimate | 12/336 | 0/248 |

Each row covers two interpolants, four rises and 48 detector settings. Of 384 combinations, 48 have nonpositive background-subtracted calibration and remain failures. The other 336 give well-resolved profiles. Blocking order zero alone or isolating +1 gives 0/384 passes at every conductivity. We require absolute error ≤0.05 throughout both meshes and integration rules. Replacing the vector power weight by a scalar does not change which settings give a match.

Leakage here divides detected order-zero power without grating contrast by detected +1 power alone at initial contrast. The test uses the worse ratio across meshes. Among matches, its minimum is 83.5%. Neither the presence of such light nor this interference mechanism is established experimentally. The previous static transmission failures and incomplete timing coverage remain. These choices are a discrete sensitivity study, without independent statistical trials or a conductivity estimate.

## Numerical checks

The [record](pupil-mat01.json.gz) stores both interpolants in rising temperature order, PCHIP first. The maximum relative error in the archived +1 field was 1.36×10⁻¹¹. Reciprocity and energy errors were at most 6.22×10⁻¹⁴ and 9.11×10⁻¹⁵. Polar and Cartesian angular kernels agreed within 2.68×10⁻¹⁴ and scalar Gaussian products matched a noncentral chi-square probability within 3.89×10⁻¹⁵. For valid profiles mesh changes were below 9.50×10⁻⁵ and integration changes below 7.14×10⁻¹³.

A local check summed amplitudes at the detector before squaring, using 96 Chebyshev points of the second kind in x, 40 Legendre points in y and 16 per time segment. It reproduced all 317,952 finite vector and scalar values within 1.77×10⁻¹² and all 13,824 undefined values. Separately integrating the measured piecewise-linear trace from a cumulative antiderivative reproduced all 55,296 pass decisions. The independent checks used the same simulated fields and digitised trace.

## Replay

Use the [original input files and software](diffraction-si30.md#replay), including the detailed output of `scripts.score_diffraction_si30` at `$D/check.detail.gz` if the result was `$D/check.gz`. Our run used `final.detail.gz`. Use an empty directory R. Retain `profiles.npz` there for the curves and validity masks.

```sh
export PYTHONPATH=src:tests:. CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 2 python -m scripts.pupil_mat01 "$D" "$R"
python -m scripts.review_pupil_mat01 "$R" "$D/check.detail.gz" "$P" result.gz
python -m unittest test_pupil_mat01
```

Unpack hexadecimal masks in C order, high bit first. Counts use vector then scalar, then the four conductivities in table order. Detector order is waist, radius then shift as listed in the plan. `positive` and `within` have shape (2,3,48,3,2,4) for mesh, angular method (vector polar, scalar, vector Cartesian), detector, beam selection, time method and conductivity. `stable` has shape (2,48,3,4) after checking the two meshes and integrations. `full` and `mimic` have (2,48,4), and `clean` has (2,48).
