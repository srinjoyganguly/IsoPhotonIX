# Where do the two saved fields differ?

In an installed local Studio session, compare the same guide at 40 and 52 cells/µm. Use the two [fine-mesh buttons](../PACKAGING.md#one-17997824-cell-snapshot-in-studio). Both snapshots stop at 18 µm/c, or 60.04153713566737 fs. With [Measure interval](../3D_SIMULATION.md#compare-the-guide-on-two-meshes) on the last transverse profile (x = 2 µm), mark y = +0.44 and −0.46 µm. Both endpoints count, giving 46 signed samples at z = 0. These endpoints exercise the interface, reversed markers and unequal spacing around the centre. They have no physical status as material edges.

The [installed comparison](mesh-range01.json.gz) gives the following changes between resolutions on each target. These are relative L2 / absolute relative mean-square change in percent. Each uses the finer trace on its own target. The acceptance limit is 5% on each whole-trace metric. The two columns cover different meshes and Meep versions and cannot measure the effect of changing hardware.

| Line | CPU 16 → 20 (Meep 1.35) | GPU 40 → 52 (Meep 1.37) |
| --- | ---: | ---: |
| Centreline | 9.554 / 4.036 | 2.038 / 1.242 |
| x = 1 µm | 11.210 / 20.326 | 2.829 / 4.177 |
| x = 1.5 µm | 12.325 / 22.410 | 2.943 / 4.492 |
| x = 2 µm | 13.922 / 25.283 | 3.005 / 4.678 |

All four coarse CPU comparisons miss. The selected interval contains 94.247% of the squared difference on the coarse CPU pair and 96.061% on the denser GPU pair. On the latter the RMS difference is 0.00414447 in field units and the local relative L2 change is 3.048%. The cursor finds the largest absolute difference in the interval at −0.36 µm. These are instantaneous field samples, without any conversion to power.

The two GPU jobs took 47.644 and 103.719 s on the RTX 3080 Ti Laptop GPU. The paired browser test sampled a 3,075 MiB increase in total board use and maximum child high water of 3,567,696 KiB. Neither is a guarantee on another system. At each resolution, the native CPU reference yields exactly the same Ex, Ey, Ez and dielectric after the storage conversion. The largest change of any of the eight ratios from the [double-precision comparison](meep-52.json.gz) is below 1.59 × 10⁻⁸.

For a browser replay, use a fresh, private local session and a new empty export directory for each target. With Chromium and the project Playwright environment available, run `node frontend/browser-guide-mesh.cjs http://127.0.0.1:PORT DIRECTORY TARGET` for `cpu` and `gpu52`. Each invocation queues two simulations. Supply both run IDs (coarse then fine) as the last arguments to inspect an existing pair. The test verifies whole and interval exports, the two marker orders, tied endpoints, keyboard and pointer actions, stale responses, corrupted profiles and display widths down to 320 px.

To replay the complete audit on the original local data use `python -m scripts.review_mesh_range01 CPU GPU output.gz`. CPU and GPU here are the acquisition folders containing the run state, package and browser records, CSV and JSON downloads, and GPU sampling records. This check also needs the original independent 40 and 52 native CPU fields in `datasets/dense-guides`. The public compact record includes digests, performance, numeric comparisons and failures. It does not contain the full field arrays.

### Installed replays

On the same build the [full snapshot audit](meep-52-range.json.gz) rechecked the offline controls and two prior CLI trials, then tested live cancellation, a second new installed Studio solve and two detached Python and notebook replays. The completed GUI job took 105.286 s. The latest Studio session including cancellation and export took 177.730 s, Python 114.306 s and notebook 141.319 s. Sampled board increases were 3,089, 3,184 and 2,999 MiB. The unchanged [admission and accuracy requirements](meep-52-studio.md) apply to all of these. Recheck with `python -m scripts.review_studio52 CLI OUTPUT --studio SESSION` using the original CLI folder, a new output filename and this second Studio session. This second acquisition is separate from the pair of meshes above.
