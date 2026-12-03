# DBR cavity decay and effective laser dynamics

Open **DBR laser cavity** in Studio, choose two or three front and rear mirror pairs independently, then add a cavity study. Set the central conductivity, select Meep CPU and run. The results show the source-free electromagnetic field, stored energy, power escaping through each mirror, power absorbed in the cavity core, and the measured quality factor. Include the optional carrier and photon model to inspect a light–current curve and the response to a current step. The gain, transparency and injection values in the example are synthetic effective parameters.

```sh
isophotonix cavity example --left-pairs 3 --right-pairs 2 --active -o laser.json
isophotonix run laser.json --study cavity-1 --output laser-run
isophotonix cavity result laser-run -o measurement.json
```

The CLI uses its registered per-user numerical environment. In a prepared source checkout whose runtime registry is in the repository, set `ISOPHOTONIX_DATA_DIR` to that checkout before running the command. A missing selected environment fails explicitly.

The Python SDK provides `isophotonix.cavity.new_dbr_project(left_pairs, right_pairs, active=True)` and `read_cavity_result(directory)`. The ordinary Python and Jupyter exports rerun the native Meep calculation, estimate loss rates and solve the optional carrier model. The locked native Meep environment includes SciPy 1.17.1. Reading the retained result and generating a project use the ordinary workbench environment.

## Passive measurement

The model is uniform across its transverse plane and propagates along z. The 1.5 µm design has a 0.25 µm core of index 3, low-index layers of index 1.5 and thickness 0.25 µm, and high-index layers of index 3 and thickness 0.125 µm. The two homogeneous exterior leads have index 1.5. Two or three low/high pairs per mirror are admitted. Changes to the physical geometry must preserve the supported layer sequence. Optional positive Meep D conductivity applies to the central layer only. The stated value is a narrow-band loss model in units of c/µm.

After a Gaussian Ex current ends, Meep records a probe every 0.125 µm/c. Three distinct time windows yield the oscillation frequency and positive amplitude decay α. The energy decay rate is κ = 2α and the loaded quality factor is Q = ω/κ. A separate transfer matrix finds the complex-frequency outgoing pole from tangential E/H continuity at every dielectric interface. The pulse and field fits use no reference pole as an input.

With the magnetic and electric fields synchronized, Meep independently integrates energy U between z = ±1.625 µm, outward Poynting flux through each surface and conductivity loss in the core. A partial energy decay rate is the time integral of its power divided by the time integral of U in the same window. The front and rear channels depend on these reference surfaces. With zero core conductivity the absorption rate is exactly zero. Its partial Q is undefined and is represented by JSON null.

Sixteen physical acquisitions varied mesh, both reflectors and core conductivity. On the finest mesh the measured and transfer-matrix Q differed by at most 0.508%. The largest difference between lost stored energy and the time-integrated output channels across fine-grid windows was 0.0944%. The three-pair absorbing cavity had Q = 101.935. Front escape, rear escape and core absorption accounted for 26.24%, 26.24% and 47.52% of the energy loss in the central window. The otherwise identical transparent cavity had Q = 198.492. Swapping asymmetric reflectors exchanged the far-side loss shares within 0.000312. This validates a longitudinal DBR example. A finite-width integrated ring has additional loss mechanisms and remains a separate calibration.

[Passive protocol](verification/dbr-loss-protocol.json) · [All measured windows and independent poles](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/2105be85033e503832e48c4da411316a7be89e4a/docs/verification/dbr-loss.json) · [Project trace equivalence](verification/dbr-loss-project.json) · [Passive replay](verification/dbr-loss-replay.json) · [Meep field synchronization](https://meep.readthedocs.io/en/latest/Synchronizing_the_Magnetic_and_Electric_Fields/) · [Meep conductivity](https://meep.readthedocs.io/en/latest/Materials/)

## Carrier and photon model

N and S denote sheet densities of carriers and photons, both in m⁻². The input current density J is in A/m². Let η be injection efficiency, e the elementary charge, τ the effective carrier lifetime and β the fraction of total linear recombination entering this optical mode. The effective sheet gain is g(N) = G(N − Ntr), where G has units of m²/s and includes modal overlap. The positive total energy loss κ is the sum of the measured front, rear and absorption rates in s⁻¹. The independent decay-fit rate is reported alongside it.

```text
dN/dt = ηJ/e − N/τ − g(N)S
dS/dt = [g(N) − κ]S + βN/τ
P_facet / area = h f κ_facet S
```

The positive steady solution gives the two facet light–current curves. A stiff Radau integrator models a current step from a dark initial condition. The gain-equals-loss threshold uses the small-β convention, with Nth = Ntr + κ/G and Jth = eNth/(ητ). The finite-β output is continuous near this conventional threshold.

For the symmetric three-pair example, the measured photon lifetime is 81.178 fs. Supplying G = 2 × 10⁻⁴ m²/s, Ntr = 10¹⁷ m⁻², τ = 1 ns, η = 0.8 and β = 10⁻⁴ gives Jth = 3.23626 kA/cm². At 0.4635, 0.9888 and 1.854 times this current density, independent BDF trajectories agreed with the Radau results within 1.63 × 10⁻⁷ in populations scaled to their natural threshold values. A separate bracketed steady-state solution agreed with the closed-form root. The Python and executed notebook replays reproduced the original arrays exactly.

This effective model assumes a single longitudinal mode, fixed passive losses, linear unsaturated sheet gain and linear carrier recombination. It supplies no measured material gain, injection efficiency or lateral mode area. Thermal feedback, gain compression, multimode competition, spatial hole burning, microscopic carrier transport and a fabricated device's threshold require additional physics and evidence.

[Rate equations and definitions from Cornell ECE 533](https://courses.cit.cornell.edu/ece533/Lectures/handout11.pdf) · [Active protocol](verification/laser-rates-protocol.json) · [Three measured-input cases](verification/laser-rates.json) · [Active Python and notebook replay](verification/laser-rates-replay.json)
