# Does the coupler phase change depend on projecting onto a local mode?

The [mesh pair](circuit-bend30.json.gz) and [translation pair](circuit-bend30-z.json.gz)
use the same upper-right launch and 19 µm between port planes. This retrospective
test replaces the MPB readout with a straight-guide field measured on each
simulation's own grid. It uses the two strong left outputs at all three frequencies.

For a packed Meep flux monitor let `Q(v) = Re Σ Eᵥ Hᵥ*`. The arrays already carry
the signs and quadrature weights. The coefficient of a device field `u` along
a straight template `v` is

```
C(u,v) = Σ (Eᵤ Hᵥ* + Hᵤ Eᵥ*) / (2 Q(v)).
```

The denominator is negative for propagation towards decreasing x. A reversed
copy with the same E and opposite H cancels in the numerator. Polarisation of
Q at u ± v and u ± i v independently checks the complex arithmetic. With
incident and transmitted reference fields a and b, compare C(u,a) directly
and C(u,b) C(b,a) via the output plane. Also fit E and H separately.

| Change | Largest phase difference vs MPB in rad, direct / via output | Largest power difference in percentage points, direct / via output | Power passes, both flux routes |
|---|---:|---:|---:|
| 24 to 28 cells/µm | 0.000612 / 0.000069 | 0.0393 / 0.0105 | 4/6 |
| Padded r24, z from 0 to +½ cell | 0.001895 / 0.001133 | 0.2044 / 0.2234 | 0/6 |

Differences compare changes between runs. The limits are 3.5 percentage points
in power, 0.12 rad in phase and 0.06 in complex amplitude for these strong
outputs. Neither route recovers any of the
six raw phase or complex tests in either pair. These failures survive a
different readout, which argues against the output projection as their main
cause. Interpreting the test assumes matching packed sample order on equal
apertures translated by whole grid cells. The launch, possible radiation and
reflections in the templates remain shared. A separate measurement of phase
along a straight rail would distinguish a length-dependent shift from a fixed
port phase. The original gates still apply.

Run `python -m scripts.check_bend30_flux` at the repository root with the
original local `datasets/bend30` archives to check the
[raw changes and pass counts](circuit-bend30-flux.json.gz).
