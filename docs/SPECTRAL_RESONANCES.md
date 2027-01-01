# Spectral resonance inspection

Open a local project, choose **Studies & results → Inspect spectral resonances**, select a recorded trace and click **Inspect measured samples**. Four bundled datasets contain IsoPhotonIX simulations of published ring geometries. A saved finite-height two-port study also opens the inspector directly beside its measured S-matrix. Select S21, S12, S11 or S22 to inspect its normalized modal power. The calibrated ring results view can inspect the channel currently plotted.

The sampled extremum, prominence, two crossing brackets, width and eligibility travel together in the inspection JSON. **Save measured samples** preserves the input. **Export Python + notebook** includes the original sample coordinates, source digests, calculation, reference result and a Jupyter notebook. Running `python run.py` in the extracted folder repeats this analysis using the Python standard library. The originating simulation has a separate project export.

## Running the same measurement in Python

```python
from isophotonix.resonances import inspect_spectrum, recorded_spectrum

trace = recorded_spectrum("ansys-r20-dense", "drop")
report = inspect_spectrum(trace, kind="peak")
line = max(report["features"], key=lambda f: f["prominence"] or 0)
print(line["wavelength_um"], line["width"]["bracket_width_nm"], line["flags"])
```

A spectrum JSON must specify `schema="isophotonix-power-spectrum"`, integer `schema_version=1`, a short `source.label`, normalized linear `power` and either `wavelength_um` or `frequency_thz`. Coordinates must be positive, distinct and strictly monotone. Each `valid_bin` value is true for a source-qualified sample, false for a rejected sample or null when eligibility is unknown. Omitting the mask marks every bin unknown. A rejected bin may contain null power and splits the trace. The routine works on 3–16,385 samples and up to 512 extrema per direction.

```sh
isophotonix resonances list
isophotonix resonances recorded ansys-r20-dense --channel drop -o ring.json
isophotonix resonances inspect ring.json --kind peak -o features.json
isophotonix resonances export ring.json --kind peak -o inspection.zip
```

For a local saved job, use `isophotonix resonances modal /path/to/runs/JOB_ID --channel S21 -o modal-power.json`. The adapter reads the original field-run passport, numerical implementation and scattering data, and retains their SHA-256 identities.

## Reading a linewidth

The reported center is a recorded frequency or wavelength sample. A plateau retains its sampled extent. For a peak, the contour is the higher of the two flanking minima encountered before a higher peak or the edge of the valid interval. A dip uses the same construction on negated power. At half the prominence, the inspector linearly interpolates wavelength only within the two measured crossing brackets. It reports both bracket intervals, the allowed width from their outer and inner edges, and the estimate between them. This discretization interval does not account for physical modeling, measurement noise or finite observation time. [SciPy prominence](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.peak_prominences.html) · [SciPy widths](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.peak_widths.html)

The spectral estimate uses `Q = (c / λ_center) / (c / λ_left − c / λ_right)`. Eligibility requires a two-sided isolated feature, normalized prominence of at least 0.01, four maximum local spacings across its width, 1.5 spacings on each side and qualified bins between both prominence bases. The allowable side-baseline difference is 25% of the prominence. A plateau, an adjacent close shoulder, a mask boundary or an inadequate grid withholds sampling-qualified Q. Unknown masks retain exploratory crossing measurements. Even a well-sampled spectrum can hide merged resonances. Time-domain poles, propagation loss and intrinsic material loss need separate measurements.

## Results on saved native fields

For the same historical time records, evaluating more DFT frequencies changed the power maximum and linewidth. Both meshes failed the sample-spacing gate on the original 0.5 nm grid. The finer grid uses the same finite time record and has no source-qualified mask at every 0.025 nm evaluation. [Native evidence and independent SciPy check](verification/resonance-inspector-native.json.gz)

| Geometry and sampling | Sampled center (nm) | Width at half prominence (nm) | Status |
|---|---:|---:|---|
| Ansys geometry, 20 cells/µm, historical 0.5 nm | 1545.500 | 1.7572 | Coarse |
| Same fields, 0.025 nm | 1545.675 | 1.6401 | Dense-bin qualification unavailable |
| Ansys geometry, 24 cells/µm, historical 0.5 nm | 1545.000 | 1.9664 | Coarse |
| Same fields, 0.025 nm | 1544.775 | 1.8333 | Dense-bin qualification unavailable |
| Ansys published TE port 2 from port 1, native frequencies | 1550.0921 | 1.4064 | Published power, no per-bin masks |

The corrected 20-cell/µm ring run gave power 0.690236 at 1545.675 nm. Its half-prominence width was 1.6401 nm. Its **absolute** half-power width was 1.6572 nm, and its finite-record Fourier spacing near the line was about 0.7466 nm. The official Ansys sample reached power 0.715322. The sampled center differs by −4.4171 nm and half-prominence width by +0.2337 nm. The corrected 24-cell/µm result reached 0.592387 at 1544.775 nm. The downloadable commercial data and the local native spectra have distinct sources. [Ansys final parameter extraction](https://optics.ansys.com/hc/en-us/articles/360042800213-Ring-resonator-getting-started-Final-parameter-extraction)

The inspected Tidy3D example supplies a plotted power trace with about 0.222 nm per horizontal pixel. Its reported central plotted drop maximum lies near 1547.01 nm. The inspector withholds a vendor sample-domain linewidth for that figure. The independent IsoPhotonIX simulation of the Tidy3D geometry supplies 241 actual bins, including one rejected bin. [Tidy3D ring notebook](https://www.flexcompute.com/tidy3d/examples/notebooks/RingResonator/)

Four independent passive-line controls recovered analytic frequency width and Q within 0.007% on uniform and irregular grids. A distant weak ripple exposed an initial false shoulder flag. The retained original alert and amended distance test distinguish it from a close doublet. Both the dense native ring and the five-bin Meep project export replayed with identical complete results in standalone Python and Jupyter. The five Meep S21 samples ended in a one-sided maximum and yielded no eligible Q. [Registered criteria](verification/resonance-inspector-protocol.json) · [Installed Studio checks](verification/resonance-inspector-studio.json) · [Python and notebook replays](verification/resonance-inspector-replays.json)
