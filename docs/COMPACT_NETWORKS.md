# Local compact scattering networks

Compose sampled optical components using their complex scattering coefficients and physical monitor planes. The bundled circuit uses the measured Meep scattering matrix of a finite-height 0.375 µm gap twice. Its two-port matrices include reflection and the propagation phase between each device's own two monitor planes. [Measured circuit input](../examples/measured-gap-network.json)

```sh
isophotonix circuit model /path/to/completed/job -o model.json
isophotonix circuit solve examples/measured-gap-network.json -o response.json
isophotonix circuit export examples/measured-gap-network.json -o circuit.zip
```

Extract the ZIP into a new folder. Run `python run.py` or open `network.ipynb` with a local Python kernel containing the pinned NumPy version in `requirements.txt`. The export includes the solver source, editable `network.json`, its digest and the expected native-grid response. An unchanged input is compared automatically. The public SDK exposes `isophotonix.circuit.model_from_job`, `solve_circuit` and `network_bundle`.

## Reference planes and connectivity

A model defines its sampled vacuum wavelengths in µm, complex matrices in `[frequency,outgoing,incoming]` order, validity mask and ordered ports. Each port has an outward direction, a local monitor-plane coordinate in µm, physical mode profile identity, and real/imaginary effective index sampled on that frequency grid. Native imports verify the completed job and recorded implementation before publishing its data. Meep imports require the version-2 backward-mode phase convention. Native Meep and FDTDX bases retain distinct identifiers. Analytical and user-supplied matrices must declare their source and conventions.

An instance names one model. Declare each port exactly once as an external port or a member of an internal pair. Each link connects opposite-facing, same-profile, same-gauge ports. Zero length joins physical monitor planes directly. A positive `length_um` adds a homogeneous single-mode segment with phase factor `exp(+i·2π·n_eff·L/λ)` and positive extinction produces attenuation. Wavelengths match to four float64 ULPs. The solver rejects incompatible sampling and masks mismatched mode indices or accumulated connector phase beyond 10⁻⁶.

For incident amplitudes `a` and outgoing amplitudes `b`, each measured block obeys `b = S a`. The connector matrix `C` exchanges internal port amplitudes with their declared propagation factors. Splitting external and internal ports gives

```text
(I − C Sii) ai = C Sie ae
be = See ae + Sei ai
```

The implementation solves that linear system directly at each wavelength. It reports the smallest singular value and condition number of the internal system. A missing source measurement, ill-conditioned matrix above 10¹⁰, or unresolved pole below the relative 10⁻¹⁰ floor masks the entire bin. The explicit mode count, sample and request limits keep evaluation local and bounded. Network scattering composition uses the standard power-wave formulation. [Circuit theory and interconnection examples](https://scikit-rf.readthedocs.io/en/latest/tutorials/Circuit.html)

## What the measured example establishes

All five original wavelengths produced circuit amplitudes agreeing with both an independent chain-matrix calculation and a scalar multiple-reflection calculation to 2.24×10⁻¹⁶. Transmission power from port 1 to port 2 ranged from 0.20538 to 0.37380 for the supplied two-gap arrangement. The largest external singular value was 0.78549. The maximum reciprocity discrepancy was 2.285×10⁻⁶ in complex amplitude, with one of five bins below the strict 10⁻⁶ diagnostic tolerance. The program retains the measured asymmetry. The Python and executed notebook exports reproduced the numerical result exactly. [Qualification receipt](verification/compact-network.json)

This calculation models single-mode propagation, independent component responses and multiple reflections at the declared planes. Radiation-mediated coupling, additional propagating or evanescent modes, mutual near-field perturbations and nonlinear behavior require a larger physical model. The assembled device has no separate full-wave or vendor benchmark in this qualification.
