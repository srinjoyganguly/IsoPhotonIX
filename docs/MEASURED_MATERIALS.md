# From measured silicon to a simulated film

Studio fits a passive dielectric to a local table of refractive index *n* and extinction coefficient *k*. Start with **Measured material · planar film**. Choose a published silicon table or load a JSON table containing a name, source, strictly increasing vacuum wavelengths in µm and paired *n* and *k*. Positive *k* means absorption for exp(−iωt). Each bundled table identifies its publication, transcription revision and license.

1. Choose fixed candidate frequencies or continuous refinement and evaluate the held-out wavelengths. The remaining wavelengths determine at most two damped Lorentz oscillators. The plot distinguishes measured, fitted and withheld values. Relative absorption checks use a *k* floor of 10⁻⁴.
2. Inspect the peak held-out errors and parameter diagnostics. Using a failed fit for an exploratory film requires explicit selection.
3. Choose Meep CPU, film thickness, illumination band and mesh. **Average tangential susceptibility over cells** integrates the physical film width across native tangential electric samples at its faces. The alternative applies to this normal-incidence planar study. The spatial heating option uses the native block.
4. Prepare and create the project. Under **Studies & results**, run the film, then inspect signed amplitudes, reflection, transmission, absorptance and the native field. **Original measured material** checks subsequent edits against the recorded material and repeats the original fit.
5. Download the fit Python and notebook for the source table, split, coefficients, numerical implementation and CSV. The completed film has its own native simulation export. The editable design and native project export retain the fit inputs.

```sh
isophotonix material fit --example silicon-295K --method continuous-variable-projection --weighting absolute-and-relative -o fit.json
isophotonix material fit-film --example silicon-295K --method continuous-variable-projection --weighting absolute-and-relative --thickness 0.35 --resolution 256 --band 0.81 0.95 --interface-sampling tangential-cell-average -o silicon-film.json
isophotonix project validate silicon-film.json
isophotonix run silicon-film.json --output silicon-film-run
isophotonix material spectrum silicon-film-run -o measured-spectrum.json
isophotonix material fit-export --example silicon-295K --method continuous-variable-projection --weighting absolute-and-relative -o fit.zip
```

Choose a new path for each output. Python provides the same operations through `isophotonix.materials`.

## Calibration and limits

For the 295 K table, the original fixed-frequency model missed the 15% held-out relative absorption limit at 16.09%. Continuous refinement with mixed weighting reduced the error to 8.55%. All six retrospective same-table cases passed. The independent nine-point Jellison comparison missed all three limits, with up to 30.65% relative absorption error. The underlying publications have nonoverlapping absorption intervals at 0.810 and 0.830 µm under the registered tolerances. The individual oscillator parameters also remain underdetermined. [Independent material and oscillator controls](CONTINUOUS_PASSIVE_FITS.md) · [Schinke et al.](https://doi.org/10.1063/1.4923379) · [Green](https://doi.org/10.1016/j.solmat.2008.06.009)

Meep ordinarily smooths the instantaneous part of the dielectric at a material interface. In this one-dimensional study, Ex lies tangent to both faces. Integrating the instantaneous permittivity and each Lorentz strength over the same electric-field cells preserves the represented thickness. For the original fit at 256 cells/µm this reduced maximum signed complex-amplitude error against its own analytical slab from 0.08450 to 0.00785. Against the separate prediction from interpolated measured optical constants, maximum R/T error fell from 0.05246 to 0.00758, and eligible phase error from 0.08729 to 0.01420 rad. Higher resolution alone did not reliably improve the original treatment. [Registered test](verification/material-film-interface-protocol.json) · [Ten native acquisitions](verification/material-film-interfaces.json) · [Meep interface documentation](https://meep.readthedocs.io/en/latest/Subpixel_Smoothing/#what-about-dispersive-materials)

With the continuously refined model at 256 cells/µm, the corresponding maximum discrepancies against the source-table slab solution were 0.006394 in R/T, 0.007761 in complex amplitude, 0.001196 in absorptance and 0.009354 rad in eligible phase. This comparison includes material-fit and numerical scattering errors. The laboratory measurements provide optical constants. The film transmission and reflection are simulated. [Original native-block failures](verification/measured-material-film.json) · [Refined native-block comparison](verification/measured-material-refined-film.json) · [Installed Studio measurement](verification/measured-material-studio.json) · [Python and notebook replays](verification/measured-material-film-replays.json)
