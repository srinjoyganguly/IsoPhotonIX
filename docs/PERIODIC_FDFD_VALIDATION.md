# Periodic dielectric-cell FDFD validation

The independent comparison covers lossless periodic dielectric cells with the electric field parallel to the invariant bars. The incident field has unit complex amplitude at the front face. Signed reflected and transmitted orders are evaluated on the physical front and rear faces. Power is normalized by incident normal flux. The frequency-domain grid conserves a discrete current. The continuum plane-wave references use physical admittance; the report records both.

| Test | Measured result |
| --- | --- |
| Unequal-index film at −25°, 0° and +25° | At 128 cells per period, the complex Fresnel amplitude differed by ≤0.001159 and power by ≤0.000510. In homogeneous material, the transmitted phase error was ≤0.000504 rad. |
| Two staggered air/glass rows, normal incidence | At 128 cells per period, maximum discrepancy from fresh Meep was 0.001746 in order power and 0.014997 rad in eligible phase. The 64→128 phase change was 0.111677 rad against a 0.06-rad limit. The translated copy showed the same sensitivity. |
| Same rows under ±20° incidence | At 128 cells per period, comparison to the independent Fourier-modal solver gave ≤0.001992 order-power difference and ≤0.006201 rad phase difference. Translating the whole grating by one eighth of its period preserved power and rotated signed amplitudes by the prescribed order-dependent phase. |
| Previously measured three-order cell | The 128-cell result missed the 0.08-rad Meep phase criterion at a 1.575 µm reflected order. Its error was +0.089171 rad. The 64→128 maximum power and phase changes were 0.054299 and 0.335394 rad. |
| Preregistered 160- and 192-cell follow-up | All 20 additional checks passed. For the three-order cell the 192-cell maxima against Meep were 0.004685 power and 0.031512 rad. The highest successive phase change over 128→160→192 was 0.044104 rad, within 0.06 rad. For the staggered grating the 192-cell discrepancies were 0.001095 and 0.008439 rad. |

The original 39 finite-difference configurations covered 123 wavelength samples. **65 of 69 primary checks passed.** Three mesh comparisons and one independent phase comparison failed their registered criteria. The later 20 checks describe the added finer grids. Phase comparisons require both powers to exceed 0.01. Omitted phase values and every weak-channel power difference are preserved in the receipts. [Primary protocol](verification/fdfd-periodic-protocol.json), [primary numerical receipt](verification/fdfd-periodic-independent.json), [refinement protocol](verification/fdfd-periodic-refinement-protocol.json), [additional meshes](verification/fdfd-periodic-refinement.json).

The independent Meep reference used a reference and device time evolution. Signed electric and magnetic field harmonics were measured separately at two exterior planes, separated into forward/backward waves, and de-embedded to the faces. Direct integration of both native time windows reconstructed the newly measured face amplitudes within 5.56 × 10⁻¹⁶. The largest final DFT drift was 1.52 × 10⁻⁸, and independent flux closure error was ≤0.00162. On the historical 1.575 µm reflected order, refining Meep from 128 to 256 cells per period changed the phase by −0.054452 rad. This exceeds the final cross-solver difference of +0.031512 rad. Both grids contribute uncertainty. The calculation establishes sensitivity at the stated meshes, and the record contains no experimental or commercial-device measurement. [Native Meep receiver and order interpretation](https://meep.readthedocs.io/en/latest/Python_Tutorials/Mode_Decomposition/).

## Reproduce the independent comparison

Use a native Meep CPU environment for the time-domain reference and a CPU environment with NumPy, SciPy and the project validation dependencies for the FDFD acquisitions. Use a fresh state directory. The analysis verifies the SHA-256 of the historical 256-cell reference against the published `periodic-te-native.json` record. The original receivers are retained in the local dataset. A full Git checkout also recovers both from commit `847635a` and verifies their exact hashes. A source archive without Git history needs those two registered receiver files for this historical comparison.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$MEEP_PYTHON" scripts/measure_fdfd_meep.py --state datasets/fdfd-cell-qualification/meep
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$FDFD_PYTHON" scripts/qualify_periodic_fdfd.py --state datasets/fdfd-cell-qualification/native
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$FDFD_PYTHON" scripts/qualify_periodic_fdfd.py --state datasets/fdfd-cell-qualification/native --refinement
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$FDFD_PYTHON" scripts/analyze_periodic_fdfd.py --state datasets/fdfd-cell-qualification --output independent.json
"$FDFD_PYTHON" scripts/analyze_fdfd_refinement.py --state datasets/fdfd-cell-qualification --output refinement.json
```

## Total internal reflection and tunnelling

At 1550 nm and 41° incidence from index 2.25 into air, the 128-cell solution gives rear-face electric amplitude **1.68467** and **zero normal power in that evanescent order**. The finite layer in this case extends the incident medium by 230 nm to set the two physical reference planes. Replacing it with a 230 nm air gap between two index-2.25 half spaces gives **36.61294% transmitted power**. The figures use the signed native electric field from the actual grid. The left panel shows the standing field on the incident side of the reflecting interface. The right panel shows the field inside the air barrier. [Field and amplitude checks](verification/fdfd-evanescent-audit.json) · [Figure provenance](verification/fdfd-evanescent-figure.json)

The 18 independent acquisitions cover both oblique-angle signs, three meshes and grazing controls. Matching the discrete field across adjacent material cells and selecting the outgoing or decaying quadratic root reproduced the complete complex field to **8.03 × 10⁻¹³**. The largest fine-grid continuum amplitude errors at 41° were 0.000812 for the reflecting interface and 0.000265 for the barrier. Exact cutoff remained masked on all three meshes. A separately registered near-critical case correctly stayed masked at 32 and 64 cells and resolved at 128. Four additional homogeneous controls proved that an index occupying exactly zero width has no effect on any of the twelve saved numerical arrays. Both exterior half spaces and every nonzero interior fraction still enforce the shortest-material-wavelength limit. [Preregistered physical limits](verification/fdfd-evanescent-audit-protocol.json) · [Zero-width material evidence](verification/fdfd-active-material.json)

An independent transient Meep measurement at 80 cells/µm gave **36.65179%** transmission through the barrier. That is **0.03885 percentage points** above the 128-cell frequency-domain result. Its largest complex-amplitude discrepancy from the continuum prediction was 0.000375. Both barrier meshes passed every registered check. For single-interface reflection, an initial half-space wrapped into the opposite absorbing layer and changed the incident amplitude by about 25%. Ending the material at the outer boundary restored the incident complex ratio to 0.999991 − 0.000005i and gave R = 1.000011, T = 0.00000143. Two scalar dielectric samples at the outermost absorbing cells still mixed the opposite media. That geometry check keeps the single-interface transient case unqualified, although its measured amplitudes agree with the frequency-domain calculation within 0.004324. [Both native measurement branches, including failed checks](verification/fdfd-evanescent-meep.json) · [Registered optical checks](verification/fdfd-evanescent-meep-protocol.json) · [Boundary material control](verification/fdfd-evanescent-meep-boundary-protocol.json)

From the repository root, the following commands acquire new CPU fields into a fresh local directory and draw the comparison from its numerical archive. The plotting environment needs Matplotlib and Pillow.

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
dir=datasets/fdfd-evanescent-reproduction
"$FDFD_PYTHON" scripts/audit_fdfd_evanescent.py --acquire --data "$dir" --output "$dir/measurement.json"
"$FDFD_PYTHON" scripts/plot_fdfd_evanescent.py --receipt "$dir/measurement.json" --data "$dir" --output "$dir/evanescent-fields.png"
```
