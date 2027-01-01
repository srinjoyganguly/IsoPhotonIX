# Reference data and local storage

The historical spatial gallery contains recorded field planes, spectra, receipts and comparison metadata. The installed core retains the original spectra, reports, physical axes and up to 40 × 40 original display samples per plane. The field description identifies compact previews. Source checkouts retain full field-plane sampling. Native results from a new simulation always use the sampling recorded by its worker.

Download the pinned original JSON once and import it on a connected or offline workstation.

```bash
isophotonix datasets import-spatial v012-calibrated-index.json
isophotonix web
```

Use the same `--data-dir` for both commands if overriding the default state directory. The importer checks the file length (18,336,848 bytes) and SHA-256 `b4be6e0bc88bf82d2b3efccc78028f237b3d80af5056c0ca8ee37314112f0289`. It refuses a changed file and preserves existing data. [Full reference JSON](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v012-calibrated-index.json) · [Dataset inventory with SHA-256, Git IDs and retrieval template](manifest.json)

## Find and restore a reference

The installed catalog lists version-pinned files with their sizes, SHA-256 digests and original Git revision. Network access is used only when you explicitly fetch one. Choose a new output in an existing directory. A verified existing file can be reused offline. A different existing output is preserved.

```bash
isophotonix datasets list --filter v011-ring
isophotonix datasets fetch docs/verification/v011-ring-arrays.npz -o ring-arrays.npz
isophotonix datasets list --filter component-library-mobile --json
```

The 89 historical numerical archives cover the planar and three-dimensional component campaigns. They occupy 708,043,460 bytes. The catalog also identifies archived scientific receipts and plots. An archive supplies the original arrays for numerical reanalysis. The Storage dialog lists each archive, its digest, availability and pinned download.

From a source checkout, restore the original input paths for existing scripts and notebooks. A restore first checks an existing output, then the local content-addressed cache under `datasets/calibration-arrays/`. By default, missing data is recovered from the pinned Git commit in local history. Network access requires `--download`. Every path is published only after its size and SHA-256 match the inventory. Existing different data is preserved.

```bash
isophotonix datasets restore --id docs/verification/v014-grating3d-lumerical-direct-r16-arrays.npz --checkout .
isophotonix datasets restore --regression --checkout . --download
isophotonix datasets restore --all --checkout .
```

The regression group contains six archives totalling 285,024 bytes. The full suite also reads eight finite-grating field archives totalling 276,927,795 bytes. Retrieve these with `isophotonix datasets restore --grating-meshes --checkout . --download`. A shallow checkout can use the download option with any restore selection. To transfer one archive from another workstation, use `datasets fetch ID --output PATH --from-file FILE`. Full-history clones retain the original Git objects. A shallow clone of the updated revision avoids transferring that history. Opening a project and starting a simulation both work offline. [Original archive identities](manifest.json) · [Calibration measurements and limits](../CALIBRATED_COMPONENTS.md)

## Recover historical reports and figures

Each archived report and figure has an immutable public URL and a content digest. Restoring a single ID works offline from a full-history checkout. The cache uses `datasets/archived-receipts/` for reports and `datasets/archived-figures/` for figures. The original public demo posters can also be restored byte for byte. The local demo page includes lossless WebP copies with identical decoded pixels.

```bash
isophotonix datasets restore --id docs/verification/meep-ports3d.json --checkout .
isophotonix datasets restore --id docs/journey-blender.png --checkout .
```

The initial Meep coupler and splitter matrices and three vector EME controls are also available offline as lossless gzip files. Restore the original JSON with the same command, for example `isophotonix datasets restore --id docs/verification/vector-eme-supercell.json --checkout .`. The catalog binds each restored file to its original SHA-256 and published commit.

The 3 December BeamZ replays (including the failed gap), planar EME, sheet-source, vector-mode, material, polarization, etched-profile, scalar-wave and Studio checks also have offline copies. For example, run `isophotonix datasets restore --id docs/verification/guide-sheet-two-band.json --checkout .` from the repository root. Entries with a `lossless_offline_copy` path can be restored from the checkout without Git history or a network connection.

The historical validation collection contains 72 reports and one vector figure from the same published revision. These supporting files include saved interface checks, mesh investigations and independent reference comparisons. Each original can be restored by its exact path. The GPU timing sources, grating and ring mesh qualifications, current evidence and full gallery spectra remain available offline. The larger grating-mesh and spatial-index regeneration checks also require the pinned optional numerical archives. [Offline restoration and independent index checks](../verification/historical-support-recovery.json)

```bash
isophotonix datasets restore --id docs/verification/v014-ring-bent-modes.json --checkout .
isophotonix datasets restore --id docs/verification/public-mode-convergence.svg --checkout .
```

Lossless offline copies cover the Lumerical r20 and r24 wall-tensor and reciprocal-wall ring reports and the Tidy3D r16 and r20 wall-tensor reports. The timing index and ring analysis commands read the original bytes and verify the registered hashes. This includes the unstable r24 run. To use the original JSON path with another reader, run `isophotonix datasets restore --id docs/verification/v014-ring3d-lumerical-r24-t3200-wall-tensor.json --checkout .` or select the Tidy3D entry in the catalog.

Both Meep electric-field multiport matrices, the v011 aligned 12 and 16 cells/µm CPU coupler and the v014 polygon splitter matrix are available in lossless offline copies. Use `python -m scripts.audit_calibration_receipts` to verify the v011 archive set from the checkout or its verified array cache. This requires the 24 v011 arrays in the catalog.

The five v014 Tidy3D grating receipts, four Lumerical-design receipts and the compact narrow return history are also available as verified offline gzip copies. The mesh, spatial and GPU timing indexes use their original logical names. For a reader that needs an ordinary file, restore it with `isophotonix datasets restore --id docs/verification/v014-grating3d-tidy3d-mirror-r16.json --checkout .`.

The native planar and finite-height elbow reports are also available offline. To recover the exact input to the crossing example, use `isophotonix datasets restore --id docs/verification/v012-layout-ports.json --checkout .`. Use `v012-layout-ports3d.json` for the finite-height study. Both retain their original filenames in the spatial calibration index. The GPU timing index includes the four finite-height stages.

The [historical straight-guide comparison](../verification/straight-registration-historical.json.gz) and [differential bend residuals](../verification/differential-bend-residual.json.gz) are stored as gzip files. Run `gzip -cd` on either file to read the full JSON offline. The [archive tests](../../tests/test_source_distribution.py) check the decompressed bytes against the SHA-256 digests from [the published MIT-licensed revision](https://github.com/srinjoyganguly/IsoPhotonIX/tree/2b85b00dad4e5c6c7a0f470ab61130efb898aaa1/docs/verification) and the protocol digests inside each report.

## Inspect and clean

```bash
isophotonix disk-usage
isophotonix cache inspect
isophotonix clean --temporary --builds --dry-run
isophotonix clean --temporary --builds
```

The final command removes abandoned exports and program-build archives created in the application's private scratch directory. Workers hold a lock until a download ends. Each eligible file carries an ownership record tied to its name, device and inode. Unknown files, links and active downloads are protected. Saved runs, projects, optional datasets, solver environments and shared package caches are outside the pruning scope. The GUI Storage view is read-only. Commands report filesystem allocation in bytes; files with multiple links may share blocks. Linux/WSL2 filesystems with user extended attributes, advisory locks and /proc are required for managed scratch.

## Review budgets

The source target is below 25 MiB excluding individually inventoried legacy artifacts. The whole checkout total remains visible. The core wheel target is below 10 MiB. New tracked files over 1 MiB and raw output formats require explicit review and provenance. The guard checks the Git index. Stage intended changes before testing. CI rehashes protected data and audits wheel contents.

```bash
python scripts/check_size_budget.py --verify-archives
python scripts/check_size_budget.py --wheel dist/isophotonix-0.14.0a3-py3-none-any.whl
```

Each retained historic file has an independent digest. Before moving any of these out of Git, verify retrieval from a versioned source and review its licensing and reproduction path. A single gallery import does not restore every archived simulation volume.

## Historical planar power and grating notebook inputs

The published planar ring spectra, grating power controls, two successive full-device power analyses and two executed grating notebooks can be recovered by their catalog IDs. The existing calibration gallery includes the complete recorded phase CSVs. To regenerate its historical indices from a checkout, the index scripts read the original report, the SHA-256-verified local cache or the pinned local Git blob. They never download a missing input automatically. A shallow checkout can recover a specific input with the explicit download option. The grating notebooks retain their original cell outputs. [Verified offline restore and regeneration](../verification/archived-component-analyses.json)

```bash
isophotonix datasets restore --id docs/verification/v011-ring.json --checkout .
isophotonix datasets restore --id docs/verification/v013-grating-notebook-replays-tidy3d.ipynb --checkout . --download
```

Six earlier Studio optical-study screenshots can be restored individually from their original published revision. For example, run `isophotonix datasets restore --id docs/verification/planar-eme-studio.png --checkout .`. The catalog records their original PNG bytes, file sizes and SHA-256 digests.

The archived isolated-bend and curved-coupler native spectra remain byte-for-byte recoverable before repeating the substructure audit. Their unpacked size is 1,123,122 bytes together. Both were independently downloaded from the pinned public revision and compared with their recorded hashes.

```sh
isophotonix datasets restore --id docs/verification/isolated-ring-bend.json --checkout . --download
isophotonix datasets restore --id docs/verification/curved-ring-coupler-spectrum.json --checkout . --download
```

Fourteen more historical study figures are individually recoverable. For example, use `isophotonix datasets restore --id docs/verification/ring-substructure-comparison.png --checkout . --download`. Their file sizes, original byte hashes and verified public revisions appear in the same catalog.

Long numerical spectra in the active source tree group adjacent values on the same line. Run `python scripts/format_spectral_evidence.py --verify` to check both their current digests and their byte-exact historical representations. Use `--restore v014-ring-phase-wall.json --output restored-wall.json` to materialize one original file in a new location. There is no numerical rounding or sample decimation in this format.

For historical ring and film audit reruns, restore any archived input by its original repository path. For example, `isophotonix datasets restore --id docs/verification/curved-ring-coupler-duration.json --checkout . --download` restores the native duration study used by the archived ring reconstruction. The guides link directly to these pinned, signed-out public JSON records. Solver source, current validation results and GUI inputs stay locally available.

Five scientific and Studio figures now use local, lossless WebP images. Every RGBA pixel and image dimension matches the original PNG. The same catalog supplies the original PNG hashes, the decoded pixel hashes and the smaller preview paths.

The original ring tail forecast, its separate 6400 µm/c observation and the bend source-duration crossover are available losslessly in a full checkout. These are numerical records under the repository MIT licence. The catalogue pins each uncompressed file to `97b4e58`. To replay the original forecast check without changing its versioned analysis code, use `isophotonix datasets restore --id docs/verification/ring-blue-tail-forecast.json --checkout .` followed by `python -m scripts.check_ring_blue_tail verify datasets/ring-matched-r24-duration docs/verification/ring-blue-tail-forecast.json NEW.json` with the native fields available. The observed record is `ring-blue-tail-observed.json.gz`. The source-duration comparison is `differential-bend-source-crossover.json.gz`.
