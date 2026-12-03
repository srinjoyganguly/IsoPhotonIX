"""Recorded nonuniform-mesh grating controls and immutable Python/Jupyter source downloads."""
from hashlib import sha256
import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from .metric_grating_sources import BASE, restore, frozen_export
from .runtime import ROOT


router=APIRouter(prefix="/api/benchmarks/metric-gratings",tags=["Benchmarks"])


@router.get("")
def measurements():
    proofs=ROOT/"docs/verification"
    compact=json.loads((proofs/"finite-fiber-metric-portable.json").read_bytes())
    focusing=json.loads((proofs/"finite-fiber-ansys-curved-area.json").read_bytes())
    if sha256((ROOT/BASE/"compact-40-members.json").read_bytes()).hexdigest()!=compact["source_index_sha256"]:
        raise ValueError("The compact grating source index differs from its measurement.")
    return dict(compact=compact,focusing=focusing)


@router.get("/compact-40/field")
def compact_field():
    proof=measurements()["compact"]
    path=ROOT/BASE/"compact-field.json"
    if path.stat().st_size>160*1024:
        raise ValueError("The signed strip field exceeds its registered size.")
    field=json.loads(path.read_bytes())
    if field["source_sha256"]!=proof["role"]["device"]["raw_sha256"] or field["wavelength_um"]!=proof["wavelength_um"]:
        raise ValueError("The displayed strip field differs from the measured acquisition.")
    return field


@router.get("/compact-40/replay.zip")
def export_compact():
    sources=restore("compact-40")
    proof=measurements()["compact"]
    worker=sha256(sources["scripts/measure_finite_metric.py"]).hexdigest()
    if any(role["worker_sha256"]!=worker for role in proof["role"].values()):
        raise ValueError("This replay differs from the acquired reference or device operator.")
    return Response(frozen_export("compact-40"),media_type="application/zip",
                    headers={"Content-Disposition":'attachment; filename="compact-metric-grating-python-notebook.zip"'})

@router.get("/vendor")
def vendor_measurements():
    from .vendor_grating_sources import CASES, EXPORT, TREE
    proofs=ROOT/"docs/verification"
    memory=json.loads((proofs/"finite-fiber-metric-memory.json").read_bytes())["registered_planes"]
    exports=json.loads((ROOT/EXPORT).read_bytes())["cases"]
    if TREE!=memory["source_tree_sha256"]:
        raise ValueError("The measured grid and export refer to different operators.")
    cases=[]
    for case in CASES:
        geometry,mesh=case.split("-")
        mesh=int(mesh)
        file=proofs/f"finite-fiber-metric-{geometry}-{mesh}nm.json"
        measured=None
        if file.is_file():
            measured=json.loads(file.read_bytes())
            if measured["registered_source_tree"]!=TREE or measured["geometry"]!=geometry or measured["mesh_nm"]!=mesh:
                raise ValueError("Inconsistent finite-grating result identity.")
        admission=([r for r in memory["admissions"] if r["mesh_nm"]==mesh] if geometry=="tidy3d" else [])
        cases.append(dict(id=case,geometry=geometry,mesh_nm=mesh,admission=admission,
                          export_sha256=exports[case]["sha256"],measured=measured))
    return dict(cases=cases,source_tree_sha256=TREE,initial_reference=memory["initial_incident_checkpoint"],
                initial_source_check=memory["initial_incident_spatial_check"])


@router.get("/vendor/{case}/replay.zip")
def export_vendor(case:str):
    from .vendor_grating_sources import CASES, vendor_export
    if case not in CASES:
        raise HTTPException(404,"Unknown registered finite grating.")
    return Response(vendor_export(case),media_type="application/zip",
                    headers={"Content-Disposition":f'attachment; filename="{case}-grating-python-notebook.zip"'})

@router.get("/vendor/{case}/field")
def vendor_field(case:str):
    from .vendor_grating_sources import CASES
    if case not in CASES:
        raise HTTPException(404,"Unknown finite-grating field.")
    record=next(r for r in vendor_measurements()["cases"] if r["id"]==case)["measured"]
    if record is None:
        raise HTTPException(404,"This finite-device acquisition has no completed fields.")
    path=ROOT/BASE/(case+"-field.json")
    if not path.is_file() or path.stat().st_size>160*1024:
        raise ValueError("Missing or oversized signed finite-device strip field.")
    field=json.loads(path.read_bytes())
    if field["source_sha256"]!=record["stages"]["device"]["raw_sha256"] or field["wavelength_um"]!=[1.55]:
        raise ValueError("The signed finite-device strip field differs from the measured source.")
    return field
