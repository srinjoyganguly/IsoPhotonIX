# How much does the detector miss?

The [original ring test](flux-si30.md) integrates flux over 1.25 × 1.5 µm windows that touch the absorbing layers. Moving every absorber out by 0.5 µm changes the x = 2 µm aperture increment by at most 0.051%. Widening the window to 2.25 × 2.5 µm adds 0.000203–0.000212 c/µm there. The added 0.5 µm strip nearest the ring carries 65.78–66.82% of this signed change. Both apertures admit radiation.

## Which comparisons hold?

For each run, divide both ends' signed energy flow by the time integral of stored energy. Subtract the isolated rate from the loaded rate. The [protocol](clearance-mat01-plan.json) compares this increment with the lower pole increment to within 10% in every 100 µm/c interval starting 20, 40 or 60 µm/c after switch-off. Each count has 24 required comparisons spanning the three windows, four receiver sets and two estimators.

| Cells/µm and fit | 1.75 | 2 | 2.25 | 2.5 | 2.5, larger volume |
|---|---:|---:|---:|---:|---:|
| 24, original | 24 | 24 | 24 | 24 | 22 |
| 24, offset | 24 | 24 | 24 | 24 | 24 |
| 32, original | 21 | 21 | 21 | 18 | 16 |
| 32, offset | 24 | 24 | 24 | 21 | 19 |

The first four columns give x in µm for the wider detector divided by integrated storage in the original 4 × 5 × 1.5 µm box. The last uses storage in the 5 × 6 × 2.5 µm box. The small detector scores zero in every case. Mesh sensitivity reaches 3.181% and maximum plane drift relative to x = 2 is 2.986%. All 24 closed-volume checks pass. Direct extended-precision quadrature reproduces all rates within 1.04 × 10⁻¹⁷ c/µm.

The finer mesh still fails both the isolated prediction and loaded rate-spread tests. For the original fit, 42/48 frequency and rate comparisons and 21/24 increments pass across grids. The offset variant passes all three mesh tests. Three original increments are unavailable. [Full results](clearance-mat01.json.gz) retain these in the denominators. Moving all boundaries together cannot identify a particular absorber. The [line test](native-mat01.md) separately checks whether the other fitted oscillation matters.

## Replay

Use the [earlier environment](aperture-mat01.md#replay) and both original local pole detail archives. Set C and D to new directories. Keep the t = 80 µm/c passive checkpoints at step 480r for the line test. We retired the temporary 24 cells/µm HDF5 states after verifying the detector data and preserved the original time series.

```sh
mkdir "$C" "$D"
for r in 8 24 32; do for b in isolated loaded; do
  "$MP" -m scripts.clearance_mat01 "$C" "$r" "$b"
done; done
"$PY" -m scripts.review_clearance_mat01 "$C" clearance.gz
```

Both 32 cells/µm runs resumed from step 17,920 after a WSL restart, using `--resume "$C/r32-$b/17920-…"` with the exact checkpoint directory for each load. For each case, a separate replay from step 15,360 crossed 17,920 without restarting and reproduced all 643 samples of time and 45 channels from 80 through 160.25 µm/c. Integrated rates also matched exactly. This checks continuity within the same simulation. Receipts change with runtime and checkpoint metadata.

To verify the restart against uninterrupted propagation from an earlier checkpoint, run in the same environment.

```sh
"$MP" - "$C" <<'PY'
from pathlib import Path
import sys
import numpy as np
from scripts import review_clearance_mat01 as q

root = Path(sys.argv[1])
q.f.preflight()
for bus, case in enumerate(q.c.a.RING):
    rows = q.read(root, 32, case)[0]
    state, = (root / f"r32-{case}").glob("15360-*/state.json")
    sim = q.c.build(32, bool(bus))
    meta = dict(q.c.stamp(bool(bus), 32), pilots=q.c.verified(root))
    prefix = q.f.restore(state.parent, sim, meta)
    np.testing.assert_array_equal(prefix, rows[:641])
    for step in range(643):
        if step:
            for _ in range(8):
                sim.fields.step()
        assert sim.timestep() == 15360 + 8*step
        np.testing.assert_array_equal(q.c.sample(sim), rows[640+step])
    sim.reset_meep()
PY
```
