# Passive Lorentz film

Measure broadband reflection, transmission and absorption from a finite-thickness dielectric at normal incidence. The calculation runs two local Meep CPU simulations with the same pulse, one in vacuum and one with the film. The example uses a synthetic oscillator and a 0.50 µm film in vacuum. Its 1.42–1.68 µm measurement band has nine frequencies.

```sh
isophotonix material example -o film-project.json
isophotonix run film-project.json --study film-1 --output new-film-run
isophotonix material spectrum new-film-run -o measured.json
```

The SDK exposes `isophotonix.materials.new_causal_film_project()`, `evaluate_material` and `read_film_result`. Save the project with `isophotonix.project.save_project`. In Studio, open the causal-film example, edit its material, run it on the Meep CPU target, inspect its spectrum and final spatial field, and export the completed job’s Python and notebook ZIP.

## Physical model and units

With the time convention exp(−iωt), the material satisfies

```text
ε(f) = ε∞ + Σj Δεj · fj² / (fj² − f² − iγj f)
n + ik = sqrt(ε), with k ≥ 0
```

Here f = 1/λ in cycles per µm of vacuum wavelength. Both resonance frequency and damping use the same ordinary frequency unit. Each passive strength Δε is positive, damping γ is positive, and ε∞ is positive. Meep evolves the auxiliary polarization of each oscillator through time. Every reported wavelength in a run uses the same medium. The declared band limits interpretation of the model; user-provided coefficients do not constitute a fit to measured n/k. [Meep material equations](https://meep.readthedocs.io/en/latest/Materials/) · [Meep Python susceptibility API](https://meep.readthedocs.io/en/latest/Python_User_Interface/#lorentziansusceptibility)

The study binds one centered, unrotated box filling the entire XY design domain. It solves the infinitely extended planar approximation along z. Its actual thickness is the box’s Z size. The 8 µm simulation cell contains a +z Ex pulse centered at −2.25 µm and two probes at −1.5 and +1.5 µm. Reported r refers to the front face, and t takes the incident amplitude at the front face to the transmitted amplitude at the rear face. The field panel contains signed final-time Ex(z) and the sampled high-frequency dielectric profile. The recorded broadband modal quantities come from Fourier samples throughout the run.

The output retains complex fields from both probes and both runs, incident-subtracted flux, R = |r|², T = |t|² and unclipped A = 1 − R − T. The independent flux measurements provide a second normalization check. The recorded validity mask requires meaningful reference power in both probes and relative Fourier-field change of at most 10⁻⁵ in the second half of the after-source period. No other solver route silently substitutes a constant dielectric for a causal material.

### Probe sampling

At odd integer resolutions the planes lie halfway between Ex nodes. With serial double-precision Meep 1.35.0 a zero-width Fourier monitor returned exactly zero at all 304 such planes in a vacuum test covering 16–320 cells/µm. The CPU film worker now samples the centre of a two-cell span at each requested plane. It checks the coordinates before reading the field. A separate time integral of the live Ex field agreed within 1.53 × 10⁻¹⁴ relative error at all 304 planes. A missing vacuum field or flux now stops the run before division.

Even resolutions keep the original point acquisition. Its spatial interpolation affects raw field amplitudes. The independent vacuum test found up to 3.62% difference from the live nodal field at 16 cells/µm. Use the stored reference and film data together for scattering ratios. Run metadata records `dft_plane_sampling` and `dft_span_um`. These checks address probe placement only. A valid spectrum can still have substantial discretisation error.

## Measured accuracy

| Cells/µm | Fractional coordinate of the film face on the z grid | Maximum absolute R/T error | Maximum absolute A error | Maximum phase error (rad) |
|---:|---:|---:|---:|---:|
| 32 | 0 | 0.04770 | 0.04617 | 0.13821 |
| 34 | 0.5 | 0.00500 | 0.00175 | 0.01332 |
| 48 | 0 | 0.02941 | 0.02817 | 0.08615 |
| 50 | 0.5 | 0.00231 | 0.00080 | 0.00615 |
| 64 | 0 | 0.02204 | 0.02018 | 0.06250 |
| 192 | 0 | 0.00732 | 0.00612 | 0.01950 |

The first 32/48/64-mesh campaign missed its preregistered power, absorption and phase gates at 64 cells/µm. A separately registered refinement kept all physical settings and thresholds fixed, including the 0.03 rad phase requirement. At 192 cells/µm all eight numerical gates passed. All 81 samples across nine meshes passed the time-stability test. The much smaller errors at nearby half-cell registrations show why the thickness and interface position must both be reported in a dispersive mesh study. The example now opens at 192 cells/µm.

The finest film measured 18.99–43.41% absorption across the band. The maximum difference between the native flux and field-derived powers was 1.62×10⁻⁸. Two independent continuum formulas for complex r and t agreed within 6.39×10⁻¹⁶. The 1,536-cell finest model took 76,398 steps per stage and 2.26 s in the native worker for the pair. Both standalone exports reran the physics and reproduced all saved arrays exactly. [Original protocol](verification/causal-film-protocol.json) · [Refinement protocol](verification/causal-film-refinement-protocol.json) · [All nine runs](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/2105be85033e503832e48c4da411316a7be89e4a/docs/verification/causal-film.json) · [Python and notebook replay](verification/causal-film-replay.json)

General three-dimensional dispersive geometry, anisotropy, Drude free-carrier response and comparison to measured material samples require separate implementations and validation.

A material can also come from a measured optical table. Studio saves the table, held-out checks, fit controls and native film provenance together. [Measured materials and interface calibration](MEASURED_MATERIALS.md)
