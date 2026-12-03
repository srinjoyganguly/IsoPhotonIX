# Multimode offset joints

Each side of the joint carries two guided transverse modes. Four independent launches each have their own straight incident reference. The complex scattering matrix records the reflected and transmitted amplitudes at physical planes 1.25 µm from the discontinuity. The electric field is real-positive a quarter-width above each guide centre. Reflecting a guide about its centre changes its odd-mode field sign.

## Planar silicon slab

The silicon strip is 0.375 µm wide and shifts laterally by 0.125 µm. The core and cladding indices are 3.48 and 1.44. An independent frequency-domain calculation matches the electric field and its normal derivative at the step. A transverse absorbing layer carries outward radiation. Expanding its box from 8 to 10 µm changes the reference powers by at most 0.00000040. An earlier hard-wall box trapped outgoing radiation and produced box-dependent results.

| Meep cells per µm | Largest power-fraction error vs independent solve | Largest complex-amplitude error |
| ---: | ---: | ---: |
| 32 | 0.004315 | 0.17045 |
| 48 | 0.001828 | 0.07289 |
| 64 | 0.001243 | 0.03924 |

At 1.55 µm the finest Meep run puts 27.62% of the left fundamental input into the transmitted first higher-order mode. The independent calculation gives 27.69%. The public working preset uses 48 cells/µm. The 32-cell result exceeds the 0.15 complex-amplitude acceptance limit, even though its power error is below half a percentage point. The data files include both the incoming and outgoing native projections from every launch and the measured matrices on each mesh. [Measurement and raw-array hashes](verification/v011-multimode-planar.json) · [Modal arrays](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v011-multimode-planar.npz) · [Native simulation](../scripts/calibrate_multimode.py) · [Audit and mesh comparison](../scripts/summarize_multimode.py).

## Signed mode convention

Meep returns signed flux overlaps when each direction is solved with its own wavevector on a +x-oriented monitor. The workbench converts these to electric amplitudes using the measured group-velocity sign as well as the phase of the electric mode. Both normal-incidence launches were checked against a separate direct field measurement and analytic Fresnel reflection. At 96 cells/µm the two maximum absolute complex-amplitude differences were 0.000000070 against the native field probe and 0.00154 against theory. The coupler and splitter phase audits use their own saved native monitor fields. Previous signed-overlap receipts and self-contained exports retain the original convention. [Fresnel samples](verification/v011-meep-fresnel-phase.json) · [Native Meep implementation](https://github.com/NanoComp/meep/blob/v1.35.0/src/mpb.cpp#L963-L982) · [Device field audit](verification/v011-meep-multiport-phase-audit.json).

## Commercial comparisons

The installed local Tidy3D mode solver was run on the same straight cross sections. Its solutions compare propagation constants and mode parity. For the offset step, the independent calculation above supplies the full complex-matrix comparison. The published Lumerical and Tidy3D eigenmode-expansion examples use different devices and provide a method comparison. No full commercial matrix for this exact joint was available in the examined examples. [Matched port measurements](CALIBRATED_VENDOR_CHECKS.md) · [Lumerical EME](https://optics.ansys.com/hc/en-us/articles/360034396614-MODE-EigenMode-Expansion-EME-solver-introduction) · [Tidy3D EME](https://www.flexcompute.com/tidy3d/examples/notebooks/EMESolver/).

## Finite-height silicon joint

The strip cross section is 0.875 × 0.25 µm in oxide, with the same 0.125 µm offset. A full-vector Meep run at 16 cells/µm launched both quasi-TE modes from both sides. At 1.55 µm the left fundamental input delivered 11.14% into the first higher-order transmitted mode. The maximum reciprocity residual across the measured power fractions was 0.000786. The collected guided output never exceeded 0.9854 of the incident power. The 20-cell default study independently repeated all four launches. At 1.55 µm its TE0-to-TE1 transmitted power is 11.58%. The maximum change over all matrix powers is 0.01126 from 16 to 20 cells/µm, and the maximum complex-amplitude change is 0.14754. The finer matrix has a maximum complex reciprocity residual of 0.01675, which is retained. Reducing port aperture or enlarging PML changes the measured 16-cell column by less than 0.0000082 in power fraction. These controls identify mesh and port-mode discretization as larger uncertainties than the tested boundary/aperture changes. [Measured 3D matrices and native modal arrays](verification/v011-multimode-finite.json).

For a long native study, `--checkpoint-dir DIR` preserves each measured reference/device pair as separate hashed stages. `--stage left-TE0` (also left-TE1, right-TE0 or right-TE1) computes one pair. Run the full program with the same settings and checkpoint directory to assemble all four independently measured columns. A source, mesh, version or array mismatch stops reuse. The standalone exported controller accepts `--checkpoint DIR` for all six calibrated presets.

## Replaying the GUI

A browser started the 48-cell planar study, checked the four displayed complex outputs and powers against the local solver report, and downloaded its result ZIP. A fresh Python process and an executed notebook ran the packaged source separately outside the checkout. Every numerical array and displayed observable was compared. The largest raw differences were 5.76 × 10⁻⁸ (Python) and 2.12 × 10⁻⁸ (notebook). The exports include elementwise tolerances and the differences for all nonidentical arrays. [Browser and replay record](verification/v011-calibration-replays.json).

All six recorded presets were opened in Chrome. The verification selected every input and wavelength of the stored matrices and compared each displayed real part, imaginary part and power to its recorded value. It also inspected the ring and grating charts, the bare-ring table and the mobile layout. [Browser verification](verification/v011-browser-records.json) · [Native Meep regressions and JAX target checks](verification/v011-native-regressions.json).


## Finite-height Python and notebook exports

A 20 cells/µm export was replayed in two fresh directories. The Python program and executed Jupyter notebook each repeated all four input modes, including an independent straight reference and a device run for each input. Both passed the saved numerical checks for every array, channel, wavelength, power and complex coefficient. The largest difference in the complex S matrix from the saved run was 1.34 × 10⁻⁷. The largest absolute raw-monitor difference was 2.36 × 10⁻⁶, within the recorded per-array tolerance. [Both replay results and tolerances](verification/v011-finite-multimode-replays.json).
