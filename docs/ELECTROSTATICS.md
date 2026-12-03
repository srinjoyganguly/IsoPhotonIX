# Electrostatic capacitance and signed fields

Choose **Dielectric-loaded electrodes · capacitance** in Studio. Open **Studies & results**, edit the electrode voltages and assign the *static* relative permittivity of each dielectric. Choose the available CPU worker and run. Inspect potential in volts, signed electric field in V/m and the static permittivity on the physical y–z grid. Positive z points from the bottom electrode to the top. Geometry z values in the design canvas are centred, while the result measures z from the bottom electrode.

The example places a 1.50 × 0.75 µm rectangular inclusion in a 4 × 2 µm cross section. At εᵣ = 4, 0/1 V and 64 × 32 cells it returns **20.70735 pF/m**. Changing the bias reverses or scales the signed fields. Capacitance is independent of bias in this linear dielectric model. Each run records both electrode charges, discrete Gauss residual and energy-derived capacitance.

## Run locally

Use the SciPy worker in the managed Meep CPU environment, or select another local Python with NumPy and SciPy using `ISOPHOTONIX_ELECTROSTATIC_PYTHON`. The tested versions are NumPy 2.4.6 and SciPy 1.17.1. The sparse solver does its numerical work on CPU. Studio probes that worker with a finite boundary-value problem before accepting a run. [Worker setup](SETUP.md) · [SciPy sparse direct solve](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.spsolve.html)

```bash
isophotonix electrostatics example --device cpu --top-volts 1 --bottom-volts 0 -o capacitor.json
isophotonix project validate capacitor.json
isophotonix run capacitor.json --output capacitance-run
isophotonix electrostatics field capacitance-run --component Ez_V_per_m -o signed-field.json
```

The unit of sectional capacitance is F/m of invariant x length. For ideal uniform extrusion, multiply by the physical length in metres to obtain F. Edge fields at the ends of a finite device require a different boundary-value problem. Both electrodes span the full top and bottom faces. The y boundaries have zero normal displacement. Rectangular non-overlapping dielectrics must span x, align to y–z cell faces, and resolve material features and gaps with at least two cells. Set the static permittivity independently of optical index. Bias-driven carriers, dielectric loss, RF frequencies and curved electrodes are outside this model.

## Numerical evidence

A cell-centred finite-volume discretisation uses series dielectric impedance across each face. The sparse direct solve determines the potential. Signed displacement then determines electrode charge. A second calculation sums the stored electric energy over distinct interior and electrode faces. The result reader independently reconstructs both charges, both field components, every flux divergence and the energy from the archived arrays. [Core protocol and measurements](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/2105be85033e503832e48c4da411316a7be89e4a/docs/verification/electrostatic-cross-section.json)

A separate non-orthogonal triangular finite-element calculation gave **44.33784 pF/m** for the registered fringing case, compared with **44.32002 pF/m** on the fine finite-volume mesh. The comparison uses the same electrodes, dielectric boundaries and depth normalization. A separate uniform-air example gave **221.48751 pF** at one metre depth, versus **221.49 pF** on the Ansys Maxwell 2D matrix screen. The historical project identifies air by name. The assumed εᵣ = 1.0006 comes from an independently documented Ansys material card. The vacuum control gives 221.35470 pF. [Fringing comparison](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/2105be85033e503832e48c4da411316a7be89e4a/docs/verification/electrostatic-cross-section.json) · [Air and vacuum controls](verification/electrostatic-maxwell.json) · [Ansys example 3, page 23](https://innovationspace.ansys.com/courses/wp-content/uploads/sites/5/2021/07/MAXW_GS_2020R2_EN_WS02.2.pdf#page=23)

The installed Studio flow measured an edited −2.5/+0.5 V design with εᵣ = 6.5. It returned approximately 21.404 pF/m and equal/opposite plate charges of about 64.213 pC/m. The standalone Python program and notebook reproduced every value in all eight native arrays bit for bit. The notebook rendered the signed field. [Installed product check](verification/electrostatic-studio.json) · [Python and Jupyter replay](verification/electrostatic-replays.json)
