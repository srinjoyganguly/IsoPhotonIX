"""Curated local tutorials and their small editable projects. Opening a guide reads files only."""
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import stat


ROOT = Path(__file__).resolve().parents[1]
MAX_RESOURCE_BYTES = 256 * 1024


@dataclass(frozen=True)
class Guide:
    id: str
    title: str
    method: str
    component: str
    level: str
    objective: str
    scope: str
    steps: tuple[str, ...]
    document: str
    project: str | None


_GUIDES = (
    Guide("strip-modes", "Inspect the vector modes of a silicon strip", "MPB eigenmodes", "Strip waveguide", "Introductory",
          "Find the effective index, electric mode area and signed forward power of a 500 × 220 nm silicon strip.",
          "Uniform propagation, rectangular lossless core and periodic transverse supercell. The published quasi-TM area comparison remains open.",
          ("Open the starter and inspect its core width, height and cladding.",
           "In Studies & results, open the strip mode study and review the polarization, mesh and MPB CPU target.",
           "Run the study and compare the electric intensity with the signed forward power density. Repeat with the other polarization."),
          "docs/STRIP_VECTOR_MODES.md", "examples/tutorials/strip-modes.isophotonix.json"),
    Guide("gap-ports", "Measure complex transmission across a finite-height gap", "Meep or FDTDX modal FDTD",
          "Waveguide gap", "Intermediate", "Recover signed reflection and transmission at the two registered waveguide port planes.",
          "The two rectangular terminal cores must share their cross section and optical material. Weak phases and unsettled wavelengths have their own masks.",
          ("Open the starter. The physical gap is the distance between the two visible rectangular rails.",
           "Edit the port study, choose an available target and check both apertures and their reference planes.",
           "Run the four directional and reference stages. Inspect S11 and S21 with their validity masks and download the result."),
          "docs/3D_PORTS.md", "examples/tutorials/gap-ports.isophotonix.json"),
    Guide("periodic-pair", "Compare two solvers on one diffraction cell", "Fourier modal and finite-difference frequency domain",
          "Periodic dielectric grating", "Advanced", "Compare the signed, propagating diffraction orders of the same TE cell using two independent methods.",
          "This finite-difference comparison uses lossless periodic bars invariant along y. Orders near cutoff and weak phases require their recorded eligibility masks.",
          ("Open the starter and inspect its periodic dielectric geometry.",
           "Review and run both saved studies with their CPU targets. Keep wavelength, incidence and material-face planes matched.",
           "Compare the two completed results in Studies & results. Inspect the order-specific power, eligible phases and unresolved bins."),
          "docs/PERIODIC_FDFD_VALIDATION.md", "examples/tutorials/periodic-pair.isophotonix.json"),
    Guide("measured-ridge", "Use measured silicon in a finite ridge", "Passive Lorentz fit and 3D FDTD",
          "Silicon ridge", "Intermediate", "Trace the fitted optical constants back to the measured table and inspect the electric field at a physical point.",
          "The bundled 295 K silicon table spans 0.80–0.96 µm. The model has separate same-table and independent validation results.",
          ("Open the fitted ridge at 0.95 µm. Under Studies & results, expand Original measured material and compare the current material with the recorded fit.",
           "Inspect the finite ridge, drive and probe. Review the available execution target before running.",
           "Run the field study and examine all three measured electric components. Download the project and portable Python/notebook."),
          "docs/MEASURED_MATERIALS.md", "examples/tutorials/measured-ridge.isophotonix.json"),
    Guide("mask-circuit", "Inspect process layers and exchange a GDS mask", "GDSII process mapping",
          "Two-layer mask", "Introductory", "Inspect a two-layer design, its mask mapping and the physical area of its exported geometry.",
          "The included process is an example. Fabrication rules and material assignments need a process definition appropriate to the intended foundry.",
          ("Open the two-layer project and inspect its geometry and process mapping.",
           "Review the layer and datatype assignments and the material and height attached to each layer.",
           "Export GDS and its sidecar. Preview the import, compare mask area and apply the imported design only when satisfied."),
          "docs/GDS_EXCHANGE.md", "examples/process-mask-project.json"),
    Guide("electrostatic", "Extract capacitance from a dielectric cross section", "Finite-volume electrostatics",
          "Coplanar electrodes", "Intermediate", "Compute the signed field, electrode charge and capacitance per unit length.",
          "The electrostatic model is invariant along the electrode length and uses the assigned static dielectric constants.",
          ("Open the dielectric-loaded electrode project and inspect the conductor voltages and dielectric.",
           "Review the cell spacing and boundary conditions in its capacitance study, then run on CPU.",
           "Compare the reported charge and energy estimates and inspect the potential and signed field components."),
          "docs/ELECTROSTATICS.md", "examples/tutorials/electrostatic.isophotonix.json"),
    Guide("planar-eme", "Match modes across a dielectric step", "Planar eigenmode expansion",
          "Waveguide width step", "Advanced", "Recover the bidirectional complex response and inspect how the internal mode basis represents the step.",
          "The scalar TE model has finite perfect-conductor transverse walls and is invariant along z. Results depend on basis truncation and mesh.",
          ("Open the two-section step and inspect the transverse domain and terminal reference planes.",
           "Review the CPU eigenmode expansion study, including the retained basis and wavelength samples, then run.",
           "Inspect signed reflection and transmission alongside the continuity and power diagnostics. Change the basis and compare."),
          "docs/MODE_MATCHING.md", "examples/tutorials/planar-eme.isophotonix.json"),
)
GUIDES = {guide.id: guide for guide in _GUIDES}


def guide_assets():
    """Original licensed documents and deterministic starter files required by a wheel or sdist."""
    return sorted({name for guide in _GUIDES for name in (guide.document, guide.project) if name})


def resource_bytes(relative, root=ROOT):
    path = root / relative
    if path.resolve() != path or not path.is_relative_to(root):
        raise ValueError("The installed guide path is invalid.")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_RESOURCE_BYTES:
            raise ValueError("The installed guide is missing, empty or too large.")
        data = stream.read(MAX_RESOURCE_BYTES + 1)
    if len(data) != info.st_size:
        raise ValueError("The installed guide changed during reading.")
    return data


def guide_catalog():
    def describe(guide, kind):
        relative = getattr(guide, kind)
        if relative is None:
            return None
        data = resource_bytes(relative)
        return {"url": f"/api/guides/{guide.id}/{kind}", "bytes": len(data),
                "sha256": sha256(data).hexdigest()}

    return {"guides": [
        {"id": g.id, "title": g.title, "method": g.method, "component": g.component,
         "level": g.level, "objective": g.objective, "scope": g.scope, "steps": list(g.steps),
         "document": describe(g, "document"), "project": describe(g, "project")}
        for g in _GUIDES
    ]}


def guide_router():
    # Release builds import the allowlist with only the standard library installed.
    from fastapi import APIRouter, HTTPException
    from fastapi.responses import Response

    router = APIRouter(prefix="/api/guides")

    @router.get("")
    def list_guides():
        try:
            return guide_catalog()
        except (OSError, ValueError) as exc:
            raise HTTPException(503, "A bundled tutorial is unavailable. Check the installed package.") from exc

    @router.get("/{guide_id}/{kind}")
    def download(guide_id: str, kind: str):
        guide = GUIDES.get(guide_id)
        if guide is None or kind not in ("document", "project") or not (relative := getattr(guide, kind)):
            raise HTTPException(404, "Unknown bundled tutorial or download.")
        try:
            data = resource_bytes(relative)
        except (OSError, ValueError) as exc:
            raise HTTPException(503, "The bundled tutorial file is unavailable.") from exc
        filename = Path(relative).name
        media = "text/markdown" if kind == "document" else "application/json"
        return Response(data, media_type=media, headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "ETag": '"' + sha256(data).hexdigest() + '"',
            "X-Content-Type-Options": "nosniff",
        })

    return router
