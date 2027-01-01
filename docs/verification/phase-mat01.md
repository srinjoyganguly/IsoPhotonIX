# Does a pulse predict both transverse planes?

The [weak odd line](aperture-mat01.md) fails all 12 magnetic phase checks against the original guide model. The line is just above the 0.67 cycles/µm reference. Correcting the propagation constant to first order using the group velocity still gives **0/12** joint phase passes.

We [compared](phase-mat01-plan.json) with a straight-guide pulse on the same mesh, including each fitted line's frequency and decay in the Fourier integral. For E and H separately we projected both planes onto the same reference mode. The ratio of the pulse projections gives a complex multiplier. Applying it to the loaded ring field at 1.75 µm predicts the field at 2 µm.

| Ey symmetry and line | Phase within 0.05 rad | Field error ≤10% | All pulse checks |
|---|---:|---:|---:|
| Even, lower | 0/12 | 0/12 | 0/12 |
| Even, upper | 0/12 | 0/12 | 0/12 |
| Odd, lower | 12/12 | 0/12 | 0/12 |
| Odd, upper | 5/12 | 9/12 | 5/12 |

The closest launches are 0.64 and 0.67 cycles/µm. Upper odd H phase errors span 0.04058–0.05613 rad. Three of six tests pass at 24 cells/µm and two at 32. The 0.64 pulse gives the same upper count. At 0.61 the high-frequency signal is too small and the odd launch fails its index gate. Lower odd H field errors span 14.02–14.20%. The amount of guided power remains unresolved.

Use A and O from the [aperture replay](aperture-mat01.md#replay).

```sh
"$PY" -m scripts.phase_mat01 "$A" "$O" result.gz raw.npy
```

[Counts](phase-mat01.json.gz) run by symmetry, carrier (0.64, 0.61, 0.67) and line. Each uses both meshes, three windows and two estimators. The plan was frozen locally before scoring. Its public replay reproduced the local array bitwise. An independent complex-exponential fit initially normalised by the reflected mode component, changing one overlap by 1.35×10⁻⁷. Retaining the original full mode norm reproduced all 144 cases within 8.89×10⁻¹³. The two pulse tests include a known delay and prescribed E and H errors.
