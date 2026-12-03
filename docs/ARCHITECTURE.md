# Architecture decisions

## One editable scene and immutable run inputs

Studio, the Python API and the CLI create the same versioned project. A project binds physical object IDs to named studies. The compiler rejects a layout that the chosen method cannot represent. Before execution the queue records the canonical project, compiled settings and source identity. Later edits affect subsequent submissions. Historical results use their saved inputs. [Project format](PROJECT_FILE.md) · [Reproducing exports](REPRODUCIBLE_EXPORTS.md)

## Native worker processes and explicit device placement

The local controller owns the queue and storage. A worker interpreter owns its solver dependencies. This allows Meep/MPB, FDTDX/JAX and BeamZ to coexist on one workstation. An NVIDIA request requires a matching probe and actual worker placement. The passport distinguishes wall time, synchronized stepping and CUDA event duration where available. Changes to field convention, geometry or monitor planes require scientific requalification. [Installation](PACKAGING.md) · [Guided ports](3D_PORTS.md)

## Evidence accompanies each result

Field arrays, material grids, axes, masks and source information belong to the recorded job. The GUI and exports use the same readers. Unresolved phases and nonconverged samples remain distinguishable from physical zeros. Small source-controlled receipts identify large local arrays by digest. Historical downloads are optional and verified. A prepared installation can run new designs offline. [Benchmark index](benchmarks.json) · [Reference storage](datasets/README.md)

## Process and circuit boundaries

A geometry, fabrication mask, process stack and compact scattering network serve different purposes. Conversion is explicit. GDS stores mask topology. Material parameters and simulation bindings travel in a checked project sidecar. Connections describe intended ports. Quantitative circuit models use measured compatible matrices and registered reference planes. [Mask exchange](GDS_EXCHANGE.md) · [Fabricated circuits](MASK_TO_CIRCUIT.md) · [Measured networks](COMPACT_NETWORKS.md)
