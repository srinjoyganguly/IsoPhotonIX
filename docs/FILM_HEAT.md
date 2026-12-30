# Optical absorption and steady film temperature

For a separate analytical example where temperature also changes the optical absorption, see [steady thermo-optic feedback](THERMO_OPTIC.md).

In a planar causal-film study, enable **Calculate steady film temperature**, choose a wavelength, specify incident irradiance in W/m², film conductivity in W/(m·K) and both face temperatures in K. The computed result shows the spatial heat source, predicted steady temperature when optical power closes, and heat leaving each face. A positive internal heat flux points along +z.

```sh
isophotonix material heat-example -o heat-project.json
isophotonix run heat-project.json --study film-1 --output heat-run
isophotonix material spectrum heat-run -o measured.json
```

The SDK offers `isophotonix.materials.new_film_heat_project()` and `read_film_result(directory)`. The measured harmonic profiles, immutable material, boundary temperatures and conductivity are included in the ordinary project export. The Python and Jupyter replays recompute the thermal result from newly simulated optical fields.

For wavelength λ in µm and complex relative permittivity ε, the incident-normalized local absorption per µm is `(2π/λ) Im(ε) |E(z)/E_inc|²`. The local complex Ex comes from a native spatial Meep DFT; the incident reference comes from the separate vacuum run. Multiplication by the specified irradiance and by 10⁶ converts the density to W/m³. IsoPhotonIX integrates it directly and compares the absorbed fraction against measured incident-subtracted face flux. Thermal output requires a stable source and spatial DFT, face absorptance of at least 10⁻⁶, absolute discrepancy at most 0.01 and relative discrepancy at most 3%. An unqualified run still exports the measured optical profile and the reasons.

The one-way model solves `−k·d²T/dz² = Q(z)` on the film with prescribed temperatures at its two faces. The piecewise-constant optical generation is integrated conservatively through each physical cell. Surface heat flux can be directed into or out of the film when the specified face temperatures differ. Thermal conductivity and irradiance are stated inputs. The calculation assumes all optical loss becomes heat locally. Lateral heat flow, substrate spreading, active recombination, thermo-optic feedback and transient heat capacity require additional models.

At 1.5390968 µm in the synthetic 0.5 µm film, the 192-cells/µm run measured integrated absorptance 0.254469 against face-flux absorptance 0.257293. With 200 MW/m² illumination, conductivity 1.4 W/(m·K) and both faces held at 300 K, the peak sampled temperature was 302.1905 K. The spatial absorption profile differed by 1.46% in relative L² from the continuous analytical solution. The maximum sampled temperature difference was 0.01345 K. Independent integration of the Dirichlet Green function reproduced the discrete thermal solution to 5.7 × 10⁻¹⁴ K. The 48-cells/µm run failed the optical balance and a near-transparent control fell below the resolvable loss floor. Both withheld a temperature prediction.

See the [registered experiment](verification/film-heat-protocol.json), [weak-absorption control](verification/film-heat-resolution-protocol.json), [complete numerical results](verification/film-heat.json), [exact standalone replays](verification/film-heat-replay.json), and [Meep's material-loss equations](https://meep.readthedocs.io/en/latest/Materials/).
