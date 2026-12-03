"""Recorded nonuniform-mesh grating controls and immutable Python/Jupyter source downloads."""
from hashlib import sha256
import json

from fastapi import APIRouter
from fastapi.responses import Response

from .metric_grating_sources import BASE, restore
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
    from scripts.export_metric_grating import create
    sources=restore("compact-40")
    proof=measurements()["compact"]
    worker=sha256(sources["scripts/measure_finite_metric.py"]).hexdigest()
    if any(role["worker_sha256"]!=worker for role in proof["role"].values()):
        raise ValueError("This replay differs from the acquired reference or device operator.")
    return Response(create("compact",40,acquired=sources),media_type="application/zip",
                    headers={"Content-Disposition":'attachment; filename="compact-metric-grating-python-notebook.zip"'})
