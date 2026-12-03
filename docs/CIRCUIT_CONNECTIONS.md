# Persistent circuit connections

A connection saves two named component ports in the design. Each port belongs to at most one connection. The saved endpoints follow their component IDs through regeneration, save, import and export. A connection can be planned while the ports are still physically apart.

![A saved connection between separated, perpendicular strips in the local 3D editor](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v015-circuit-planned.png)

The two strips above are 5 µm apart with a 90° facing error. **Align connection** moves the selected strip so its port meets the fixed one at x = 4 µm. The same saved ID follows the joint through undo, redo, disconnect, reload and JSON reimport. Seven Chromium scenarios verified this workflow with the library collapsed. [Aligned editor view](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v015-circuit-aligned.png) · [Import the planned design](verification/v015-circuit-planned-design.json) · [Import the aligned design](verification/v015-circuit-aligned-design.json) · [Browser verification](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v015-circuit-browser.json).

## Connect two strips in the editor

1. Open a strip in the 3D editor. Place a second strip from the component library.
2. Open **Component connections**. Select the moving strip’s **in** port and the fixed strip’s **out** port.
3. Choose **Connect without moving** to record a planned connection. Inspect its separation in micrometres, opposing-angle error and width. A dashed line shows the planned link in the viewport.
4. Choose **Connect and align** for equal-width ports. The moving component rotates and translates as one piece. The same connection ID survives. Coincident, oppositely directed, width-matched endpoints show an aligned joint.
5. Select **Disconnect** to remove the saved link. The solids retain their positions. Deleting an instance also removes its attached links. Undo restores the instance and the links together.
6. Export the design as JSON, Python or a Jupyter notebook. The stand-alone geometry program and notebook reproduce the saved geometry and connections. The notebook displays each pair’s current alignment.

**What the field solver sees.** Both Meep and FDTDX use the materials and physical solids. A gap remains a gap until geometry changes. The alignment check measures positions, directions and widths. A mode mismatch, radiation loss or manufacturing violation needs its own study. General obstacle-avoiding routing, hierarchy, process layers, Boolean operations, GDS round-trips and fabrication design-rule checks remain in the [product checklist](NEXT_CHUNKS.md).

## Insert a physical route

Choose the offset-waveguides starter in Studio. In the component connections panel, select the planned link and set a minimum centreline radius in µm. **Preview route** displays the generated mask, actual terminal positions, guide width and height, arc length and minimum radius. **Insert waveguide** adds the accepted component and two aligned links as one undoable edit. An intervening solid, insufficient radius, incompatible port or out-of-domain route prevents insertion and preserves the design. [Measured browser preview](verification/circuit-route-studio.png)

This operation supports opposing coplanar ports with matching physical rectangular faces, widths, heights and material. A zero transverse offset gives a strip. For longitudinal span L and signed transverse offset d, the smooth centreline is y = d[1 − cos(πx/L)]/2. Its minimum centreline radius is 2L²/(π²|d|). Collision checks use the polygon that reaches the solver and all overlapping physical solids, including hidden objects. Process clearance and foundry design rules need their own checks.

A 6 µm longitudinal span with a 2 µm offset produces 6.3921998016 µm centreline length and 3.6475626111 µm minimum radius. Two real Meep field studies compared this routed geometry with the same two separated access guides. Both used the same current, 197 × 109 × 41 grid, 624 steps and 65 fs duration. The route changed 3,775 dielectric cells. At the recorded final time the output-window peak |Ey| was 0.392227 with the route and 0.116953 without it (arbitrary source units). These are dipole field snapshots. Normalized port transmission needs a separate modal study. [Full field comparison](verification/circuit-route-field.json)

## Measured fields of a connected pair

Two 2 µm strips were driven by the same Ey point current on NVIDIA. The first study had a 0.6 µm gap. The second moved the ends together, retaining the same connection ID. Both used 482,560 cells, 294 time steps and the same source, time window and coordinate axes. Alignment changed 640 displayed material cells. The relative L2 difference between the two final vector fields was 0.1717.

![Measured Ey field between separated and aligned strips, with the material boundaries drawn from each numerical grid](https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/v015-circuit-fields.png)

The planned and aligned device stepping times were 0.435 s and 0.694 s on the GPU event clock. Fresh executions of the aligned result’s Python program and unchanged notebook on NVIDIA reproduced all eleven field, material and coordinate arrays byte-for-byte. The saved connection also matched in both offline design programs. These dipole fields measure the response of the two layouts. Guided-port transmission requires a separate calibrated port measurement. [Field and timing verification](verification/v015-circuit-gpu-fields.json).

Unpack the design archive and import `geometry.json` in the editor to inspect the named ports. Each field archive includes the measured arrays and an editable program and notebook so you can repeat the run locally. [Connected design](https://github.com/srinjoyganguly/IsoPhotonIX/releases/download/v0.13.0a1/connected-strip-design-v0.13.0a1.zip) · [Separated-strip field study](https://github.com/srinjoyganguly/IsoPhotonIX/releases/download/v0.13.0a1/planned-strip-gpu-fields-v0.13.0a1.zip) · [Aligned-strip field study](https://github.com/srinjoyganguly/IsoPhotonIX/releases/download/v0.13.0a1/connected-strip-gpu-fields-v0.13.0a1.zip).

## Work with an exported design

The Python program contains the full editable design in `GEOMETRY`. From the unpacked design archive, use the bundled helpers to inspect a saved pair or align it. The same helpers are included in finite-layout field study exports.

```python
from geometry import GEOMETRY
from workbench_runtime import connect_ports, connection_status, disconnect_ports

edge = GEOMETRY["connections"][0]
a, b = edge["a"], edge["b"]
aligned = connect_ports(
    GEOMETRY, a["component_id"], a["port"], b["component_id"], b["port"],
    align=True, fit_domain=True,
)
print(connection_status(aligned))
disconnected = disconnect_ports(aligned, edge["id"])
```

Version 1 and earlier version 2 documents open with their original geometry. Existing drafts retain their old representation until the first saved connection. The optional `connections` array belongs to version 2. Import rejects dangling endpoints, duplicate connection IDs, self-connections and a second link on an occupied port.
