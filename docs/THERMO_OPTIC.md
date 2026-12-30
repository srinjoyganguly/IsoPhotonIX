# Steady thermo-optic feedback in the synthetic film

Heating a film can shift its optical resonance. The changed field then alters where the film absorbs light. Use this analytical study to see how that feedback changes transmitted phase, absorbed power and peak temperature. It runs on a CPU with the ordinary IsoPhotonIX installation.

## Run the example

```sh
isophotonix material heat-example -o heat-project.json
isophotonix material thermo-optic heat-project.json --study film-1 -o feedback.json
isophotonix material thermo-optic heat-project.json --bundle feedback.zip
```

The ZIP includes the selected numerical inputs, reference JSON, two CSVs, Python source, an executable notebook and the licence. Extract the folder and run `python replay.py` or open `replay.ipynb` there with Python 3.11 and NumPy 2. Each writes a new `replayed.json`. Use separate extraction folders to run both. No Meep, SciPy, project checkout or network connection is needed for the replay.

The Python SDK accepts the same project. For a stronger heating test, change the incident irradiance in W/m².

```python
from isophotonix.materials import new_film_heat_project, thermo_optic

project = new_film_heat_project()
project.studies[0].settings.heat_flow.irradiance_w_m2 = 2.4e9
report = thermo_optic(project, eta_per_k=0.0005)
for key in ("fixed", "coupled"):
    row = report[key]
    print(key, row["A"], row["peak_sampled_k"])
print(report["transmission_phase_change_rad"])
```

At 1.5390968 µm the example above predicts absorptance increasing from 0.257224 to 0.271909 and the sampled peak from 326.427 to 328.707 K. The default project supplies 200 MW/m², for which the corresponding peaks are 302.202 and 302.216 K. These are predictions for an **assumed** temperature dependence. The coefficient is not an experimental material measurement.

## Inputs and conventions

Keep the original editable 0.5 µm Lorentz film, vacuum surroundings, nine frequencies, conductivity 1.4 W/(m K) and two 300 K faces. Edit only the heat study's wavelength index and irradiance (positive through 2.4 GW/m²). The application orders the bins by increasing vacuum wavelength. The registered research script `scripts.thermo_si30` counts by increasing frequency, so script bin 6 corresponds to application bin 2 at 1.4771517 µm. Both label the central bin 4.

The local resonance in cycles/µm changes as `0.81 × [1 − eta × (T − 300 K)]`. Set `--eta-per-k` between −0.0005 and +0.0005 K⁻¹. Zero recovers the fixed oscillator. The model assumes continuous illumination, uniform lateral conditions and local conversion of all optical loss into heat. It accepts no fitted material table or completed run directory. Use [the measured spectrum route](FILM_HEAT.md) for saved Meep fields and the original flux and source qualification checks.

The complex electric reflection and transmission amplitudes use real and imaginary pairs at the entrance and exit respectively. Incident power is unity. The transmission phase change is the principal argument of the coupled amplitude divided by the fixed amplitude. In `centres.csv`, `k` is the extinction coefficient and `mid_k` the temperature in kelvin. `faces.csv` lists heat flux in W/m², positive towards the exit. Depth starts at the illuminated surface.

## Verification

The calculation matches fields across 96 slices and integrates their local loss by quadrature. Each iteration checks absorption against Poynting flux and recomputes conduction. It requires a temperature residual at most 10⁻⁹ K. A second starting temperature, a 192-slice refinement and a homogeneous optical control check the solution. The [independent protocol](verification/thermo-si30-protocol.json) also tests the continuous coupled equations by collocation and a separate transient control. The SDK reports the steady result only.
