# Scalar wave optics

Propagate a monochromatic beam across two transverse dimensions in a homogeneous medium. Start with a Gaussian waist, a focused circular pupil, or a focused rectangular slit. Studio retains the complex field on every requested plane and lets you inspect intensity, qualified phase, and the launch pupil. The study uses NumPy on CPU or JAX complex128 FFTs on a verified NVIDIA CUDA device.

## Run and inspect

1. Create a project with **Scalar wave optics · beam and pupil**. In **Studies & results**, select a preset and an execution target.
2. Set vacuum wavelength, medium index, physical aperture or waist, transverse sampling, padding and propagation planes. The scene controls the transverse window and propagation length. The first distance is zero.
3. Add the study and run it. Choose an observation plane and display. Click the image or use its arrow keys for the physical coordinates and signed complex field at a stored sample. The colour range for intensity is local to the displayed plane. Grey phase pixels are withheld.
4. Download the full plane JSON for every native sample at the selected distance. Download the results archive for all physical planes or the Python and Jupyter bundle to recompute the study offline. The run passport records the actual device, grid, versions and timings.

The same project is available from the installed command line. Output paths below must be new.

```sh
isophotonix wave example circle --device cpu -o focused-pupil.json
isophotonix project validate focused-pupil.json
isophotonix run focused-pupil.json --study wave-1 --output focused-pupil-run
isophotonix wave plane focused-pupil-run --index 2 --samples 512 -o focus.json
```

```python
from isophotonix.wave_optics import new_wave_project, read_wave_plane
from isophotonix.project import save_project

project = new_wave_project("slit", device="gpu")
save_project(project, "slit-on-gpu.json")
plane = read_wave_plane("focused-pupil-run", 2, samples=512)
print(plane["actual_device"], plane["summary"]["scene_z_um"])
```

## Physical convention

All spatial dimensions and vacuum wavelengths use µm. The scalar amplitude has arbitrary units. The phase convention is exp(−iωt), and positive distance propagates along +z from the input at scene coordinate −Lz/2. Arrays use indices [plane, y, x]. Transverse samples are spaced by Lx/Nx and Ly/Ny and include the origin. Uniform illumination requires a finite pupil. The Gaussian input is exp[−(x²+y²)/w₀²], with w₀ the 1/e **field** radius. For a slit, the amplitude transmission is averaged over the exact cell intersection. Circular edge cells use 8 × 8 subpixel quadrature.

For transverse frequencies fx, fy in cycles/µm, the propagator is exp[2πiz√((n/λ)²−fx²−fy²)]. The outgoing branch has positive real or imaginary square root. Propagating harmonics advance in phase and evanescent harmonics decay. The optional lens applies the ideal quadratic phase −πn(x²+y²)/(λf) once at the source. This paraxial model is intended for small angles. High-aperture vector focusing, polarization conversion, material interfaces and power in watts require a different physical model. The 3D Meep layout study supports finite dielectric solids.

The scalar forward flux weights the angular power spectrum by Re(kz)/k. Full-domain integrated intensity can decrease as evanescent components decay. The finite detector window can capture a different fraction at each distance. The reader independently reconstructs total intensity and axial flux from the launch spectrum and verifies the native crop and moments.

## Sampling and qualification

- Use even 32–512 transverse sample counts and padding factors 1–4. Limits are 2,359,296 padded cells, 2,400,000 archived complex samples and 2–12 observation planes.
- The Gaussian radius and each finite aperture dimension must span at least four samples. The pupil must remain inside the launch window. Quadratic lens phase must stay below Nyquist across its illuminated support.
- Each plane reports source-edge, padded-edge, near-Nyquist and under-resolved transfer energy. The respective limits are 0.5%, 1%, 1.5% and 1%. Transfer slope is tested in both transverse directions. The example with a 16 µm unpadded window propagated 400 µm fails this check and retains its native field and inconclusive flag.
- Phase is withheld wherever the local intensity is at or below 10⁻⁸ times the plane's peak, or the entire plane is inconclusive. Second-moment beam radii require at least 99% captured intensity and a qualified plane. Hard-edged pupils can have extended sidelobes that make these moments sensitive to the physical window.
- The current numerical acceptance checks answer sampling questions within this scalar model. An accepted plane alone does not establish that paraxial optics describe a given high-angle experiment. [Angular-spectrum sampling](https://doi.org/10.1364/OE.17.019662), [scalar diffraction and optical propagation](https://interactivetextbooks.tudelft.nl/interactive-optics/content/Chap6_Diffraction/DiffractiveOptics_2022_01Clean.html).

## Measured controls

All thresholds were recorded before each acquisition. The 632.8 nm controls used two native CPU meshes per design. The three coarse designs also ran on an NVIDIA GeForce RTX 3080 Ti Laptop GPU. Both targets retained all signed fields and masks.

| Control | Recorded result |
| --- | --- |
| Gaussian, w₀ = 3 µm, distances through 90 µm | Maximum paraxial width difference 0.179% and on-axis phase difference 0.000560 rad. |
| Circular pupil, 12 µm diameter, 80 µm focus | Fine-grid first dark radius 5.16325 µm, Airy prediction 5.14538 µm. |
| Slit, 8 × 16 µm, 80 µm focus | Fine-grid first minima 6.38009 and 3.17911 µm, sinc² predictions 6.328 and 3.164 µm. |
| Direct real-space Rayleigh–Sommerfeld quadrature | Seven independently integrated final-plane points per accepted case. Largest complex error relative to the plane peak across the six CPU cases was 0.00480. |
| CPU versus GPU | Largest complex field difference relative to peak 5.58 × 10⁻¹⁶. All coordinates, pupils and masks matched bit for bit. Synchronized native CUDA event intervals were 0.549 s for the Gaussian, 0.634 s for the circle and 0.443 s for the slit. Intervals include dispatch and synchronization. |
| Reproducibility | Both targets replayed the circular pupil using the standalone Python and executed Jupyter notebook. Every native array matched bit for bit. The original GPU replay exposed an overly strict device-name prefix check; the corrected controller verifies the recorded NVIDIA device and passed both replays. |

See the [registered controls](verification/scalar-wave-protocol.json), [CPU results](verification/scalar-wave-cpu.json.gz), [GPU results](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/bcc35cb6a63d9a0bb8b4dfb9ea53ed54418d5f26/docs/verification/scalar-wave-gpu.json), [cross-target fields and timings](verification/scalar-wave-devices.json), [CPU replay](verification/scalar-wave-cpu-replay.json), [GPU replay](verification/scalar-wave-gpu-replay.json) and [installed Studio check](verification/scalar-wave-studio.json).

A separate CPU benchmark used the Ansys tutorial's 355 nm wavelength and 12.5 µm input radius. From the simulated radii over 0–1000 µm, the inferred Rayleigh range was 1382.687 µm and far-field divergence 9.04037 mrad, compared with the tutorial's rounded 1383 µm and 9 mrad. Against Tidy3D's published analytical Gaussian source across the sampled planes, the largest peak-normalized complex error was 1.95 × 10⁻⁵. The comparison covers the freely propagating source model. The tutorial's singlet-lens system and commercial FDTD fields were outside this acquisition. [Ansys worked input](https://optics.ansys.com/hc/en-us/articles/11076041042067-How-to-model-laser-beam-propagation-in-OpticStudio-Part-1-Gaussian-beam-theory-and-ray-based-approach), [Lumerical source convention](https://optics.ansys.com/hc/en-us/articles/360034382854-Plane-wave-and-beam-source-Simulation-object), [Tidy3D scalar beam implementation](https://docs.flexcompute.com/projects/tidy3d/en/v2.12.0/_modules/tidy3d/components/beam.html), [registered external controls](verification/scalar-wave-vendor-protocol.json), [measured external comparison](verification/scalar-wave-external.json).


## Measure primary astigmatism

In the scalar optical bench, select **Astigmatic circular pupil**, choose the CPU or available NVIDIA GPU and set the signed RMS coefficient and orientation. The two optical fields use identical transverse sampling, input power, aperture, medium, focal distance and padding. Set the observation plane to the lens focal length. Inspect the measured wavefront error, the aberrated intensity and the matched ideal intensity. Both focal intensity maps share a physical colour scale.

```sh
isophotonix wave example astigmatism --device cpu --rms-waves 0.10 --axis-deg 25 -o aberrated.json
isophotonix run aberrated.json --study wave-1 --output aberrated-run
isophotonix wave plane aberrated-run --index 2 --samples 512 -o focal-comparison.json
```

With pupil radius R, let ρ²=(x²+y²)/R². The signed coefficient C multiplies √6 ρ² cos[2(φ−θ)], where the angle θ increases from +x toward +y. The coefficient is in **vacuum waves of optical path difference**, so |C|λ is the continuous RMS optical path error in µm. The launch phase changes by 2π times this signed error in waves. The measured RMS removes the area-weighted pupil mean and weights boundary pixels by their fractional coverage. A quarter-turn reverses the sign. [Noll’s normalized circular-pupil modes](https://doi.org/10.1364/JOSA.66.000207), [POPPY wavefront-error conventions](https://poppy-optics.readthedocs.io/en/latest/wfe.html).

**On-axis Strehl** divides the measured intensity at x=y=0 by that of the independently propagated clear pupil at the same point. **Sampled peak Strehl** divides the two transverse image maxima at the nominal focal distance. Peak coordinates are physical sample centres. Both ratios require qualified native optical fields, ≥95% cropped power in both windows, interior maxima, at least four points across the nominal Airy FWHM and a ≤3% pupil RMS sampling error. A failed check withholds the ratios and preserves both complex fields. The current scope is a monochromatic, uniformly illuminated unobscured circular pupil with a single thin lens, |C|≤0.30 waves, at least 24 samples across the diameter and R/f≤0.20. Peak search is transverse at a single specified distance.

The registered CPU bench used λ=0.6328 µm, a 12 µm diameter, an 80 µm focal distance and a 48 × 48 µm window. For C=0.10 waves at 25°, the 192² grid with 3× padding gave **0.673335** for both Strehl ratios. Independent polar integration and the analytic on-axis series both gave **0.671319** in the paraxial focal limit. Refining to 256² changed the result by 0.000224, and increasing padding to 4× changed it by 0.001400. The signed quarter-turn gave a relative complex-field L2 difference of 2.19 × 10⁻¹⁶. The C=0.225 unpadded control failed both focal-plane sampling checks. The nine qualified cases agreed with the on-axis reference within 0.002279. The standalone Python and executed Jupyter exports reproduced all nine CPU arrays bitwise, including the independently measured ideal focal field. These are numerical controls within the stated pupil model. [Registered protocol](verification/pupil-astigmatism-protocol.json), [native results and references](verification/pupil-astigmatism-cpu.json.gz), [offline replay](verification/pupil-astigmatism-cpu-replays.json).


The 0.10-wave case also ran on the NVIDIA GeForce RTX 3080 Ti Laptop GPU. Five native transforms covered the aberrated planes and matched reference. The recorded CUDA event interval was 0.349160 s, including 0.012097 s for the reference pair. The maximum absolute CPU–GPU differences were 1.405 × 10⁻¹⁵ in the propagated complex field and 1.160 × 10⁻¹⁵ in the ideal focal field. Both Strehl ratios differed by 4.45 × 10⁻¹⁶. All nine arrays reproduced bitwise in the separate GPU Python and executed notebook runs. [GPU fields and timings](verification/pupil-astigmatism-gpu.json), [GPU replay](verification/pupil-astigmatism-gpu-replays.json), [installed desktop and mobile check](verification/pupil-astigmatism-studio.json).
