# GDSII mask exchange

IsoPhotonIX exports planar masks and imports external boundaries as finite-height solids. A separate, explicit process stack maps every GDS layer/datatype pair to a material record and a vertical interval in micrometres. You can save that mapping with a schema-v2 project. The included two-layer project places two instances of a strip on layer 7, datatype 3 and a ring with a bus on layer 30, datatype 1. [Example project](../examples/process-mask-project.json)

## Run locally

Install `pip install 'IsoPhotonIX[gds]'` from a distribution that contains this feature. In the development checkout you can use the registered FDTDX Python with gdstk installed. You can also set `ISOPHOTONIX_GDS_PYTHON` to a local Python executable with gdstk. The mask worker runs on CPU and imports no electromagnetic solver. IsoPhotonIX tested gdstk 1.0.0. [gdstk library and units](https://heitzmann.github.io/gdstk/library/gdstk.Library.html)

To use the example’s **declared** layer numbers, extract its process object. A new suggestion from `gds stack` assigns sequential layer numbers. Review and edit that suggestion before exchanging your own design.

```sh
python -c "import json, pathlib; p = json.loads(pathlib.Path('examples/process-mask-project.json').read_text()); pathlib.Path('process.json').open('x').write(json.dumps(p['process'], indent=2))"
isophotonix gds export examples/process-mask-project.json --process process.json -o mask.gds --sidecar identity.json
isophotonix gds import mask.gds --process process.json --sidecar identity.json -o restored.json
isophotonix gds import mask.gds --process process.json -o masks-only.json
```

Use `isophotonix gds stack DESIGN.json -o proposed-process.json` for a new draft. The SDK exposes `isophotonix.gds.export_gds`, `import_gds`, `suggest_process` and `validate_process`. Export requires new file paths. Import returns `geometry`, `process`, `hierarchy` and `report`. A CLI import saves a new project containing the recovered geometry and mapping. Original solver settings stay in the original project.

## File contents and precision

- Each process layer has `name`, integer `layer` and `datatype`, `z_min_um`, `z_max_um` and one complete validated optical `material`. Export requires one matching material and height for each solid. The preview visibility toggle has no effect on a physical mask. Shared-volume masks assigned to different materials are rejected because raw GDS cannot determine their material priority.
- A bare GDS file carries planar boundaries and cell references. Import applies the supplied process stack, emits editable extrusions, and stores the original supported cell tree. Re-export checks that the tree still describes the edited mask. Omit the old tree after intentional geometry changes. Specify `--top-cell NAME` for multiple independent roots.
- The optional identity JSON restores the exact original scene, including component instances, material models, object IDs and port connections. IsoPhotonIX verifies GDS, process and geometry hashes and compares the actual per-layer occupied masks with an exclusive-or operation at the database precision. A plain GDS file provides no port or optical material identities.
- New streams use 1 µm user units and 0.001 µm database precision. Import reads the external units, converts XY coordinates to µm and retains the original physical database precision. Curved primitives become polygons; the circle approximation uses a half-database-unit chord tolerance before grid rounding. Component instances use GDS cell references. Polygon mask area is the per-layer union in µm². The separate summed polygon area counts overlaps more than once.
- The supported interchange subset includes BOUNDARY and SREF with translation, rotation, magnification and reflection. Paths, texts, cell arrays, absolute transform flags, external properties and ambiguous cell names require explicit conversion. Imported polygons with cutline holes are split into filled simple boundaries when necessary, then checked against the original mask. The file limit is 4 MiB, with at most 512 editable solids, 512 cells, 4,096 stored and expanded elements and 32 hierarchy levels.

Independent KLayout 0.30.2 batch inspection measured occupied areas of 2.000000 and 11.280392 µm² in the supplied example. Both layers had zero XOR area after importing the bare stream and exporting its preserved hierarchy. These are geometry checks at 1 nm database precision. [Validation receipt](verification/gds-klayout.json) · [KLayout Region API](https://www.klayout.de/doc/code/class_Region.html)

## OASIS masks

Choose **OASIS** under **Mask format** in Studio or pass an output path ending in `.oas` or `.oasis` to `isophotonix gds export`. The same import command reads either format. In WSL, the local gdstk worker reads and writes compressed OASIS streams, verifies the signature when present and writes CRC32 on export. The optional identity JSON binds to the exact bytes, top cell and physical layer stack. Without that sidecar, the mask provides material contours and hierarchy. Object identities and schematic connections require the sidecar.

Reference and polygon repetitions expand within the editable hierarchy budget. For foreign files, geometrical labels, paths and custom properties require explicit conversion. Standard storage hints from KLayout and gdstk are accepted. The `gds to-ports` command accepts OASIS for the same finite-height rail geometries as GDSII and runs KLayout checks on the original bytes. A reflected six-instance array was exchanged with KLayout at 1 nm precision. The positive two-gap OASIS mask produced the same native solver configuration digest as its GDSII counterpart. In the routed Studio example, both streams preserved 5.195782 µm² and two saved connections. [Measured browser checks](verification/oasis-exchange.json)
