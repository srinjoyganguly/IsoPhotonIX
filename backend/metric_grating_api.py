"""Recorded nonuniform-mesh grating controls and immutable Python/Jupyter source downloads."""
import csv
from hashlib import sha256
from io import StringIO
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

def vendor_index(key="cases"):
    from .vendor_grating_sources import CASES, TREE
    index=json.loads((ROOT/"docs/verification/finite-fiber-metric-observations.json").read_bytes())
    if index["schema"]!=1 or index["source_tree_sha256"]!=TREE or set(index.get(key,{}))-set(CASES):
        raise ValueError("Invalid full-grating physical observation index.")
    return index.get(key,{})


def observed_asset(relative,digest,ceiling):
    from .vendor_grating_sources import observation_body
    _,data=observation_body(ROOT,relative,ceiling)
    if sha256(data).hexdigest()!=digest:
        raise ValueError("The registered measured grating asset has changed.")
    return json.loads(data)


@router.get("/vendor")
def vendor_measurements():
    from .vendor_grating_sources import CASES, EXPORT, TREE
    proofs=ROOT/"docs/verification"
    memory=json.loads((proofs/"finite-fiber-metric-memory.json").read_bytes())["registered_planes"]
    exports=json.loads((ROOT/EXPORT).read_bytes())["cases"]
    if TREE!=memory["source_tree_sha256"]:
        raise ValueError("The measured grid and export refer to different operators.")
    cases=[]
    registered=vendor_index()
    transients=vendor_index("transients")
    receivers=vendor_index("filed_receivers")
    for case in CASES:
        geometry,mesh=case.split("-")
        mesh=int(mesh)
        measured=None
        if case in registered:
            file=f"docs/verification/finite-fiber-metric-{geometry}-{mesh}nm.json"
            measured=observed_asset(file,registered[case]["result_sha256"],96*1024)
            if measured["registered_source_tree"]!=TREE or measured["geometry"]!=geometry or measured["mesh_nm"]!=mesh:
                raise ValueError("Inconsistent finite-grating result identity.")
            if case in receivers:
                receiver=receivers[case]
                if geometry!="lumerical" or receiver["source_archive_sha256"]!=measured["stages"]["device"]["raw_sha256"]:
                    raise ValueError("A filed mode refers to a different native grating device.")
                measured={**measured,"filed_receiver":receiver["comparison"]}
        admission=([r for r in memory["admissions"] if r["mesh_nm"]==mesh] if geometry=="tidy3d" else [])
        cases.append(dict(id=case,geometry=geometry,mesh_nm=mesh,admission=admission,
                          export_sha256=exports[case]["sha256"],measured=measured,has_transient=case in transients))
    return dict(cases=cases,source_tree_sha256=TREE,initial_reference=memory["initial_incident_checkpoint"],
                initial_source_check=memory["initial_incident_spatial_check"])


@router.get("/vendor/timings.csv")
def vendor_timings():
    """Download only completed native reference and device stages, using the original acquisition clocks."""
    fields = ("cells", "steps", "dt_seconds", "observed_fs", "elapsed_cuda_seconds",
              "synchronized_seconds", "compile_seconds", "global_framebuffer_peak_mib",
              "gpu", "jax", "raw_sha256", "telemetry_sha256")
    out = StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(("case", "mesh_nm", "stage", "nx", "ny", "nz", *fields))
    for case in vendor_measurements()["cases"]:
        if case["measured"] is None:
            continue
        for name in ("reference", "device"):
            stage = case["measured"]["stages"][name]
            writer.writerow((case["id"], case["mesh_nm"], name, *stage["shape"],
                             *(stage[key] for key in fields)))
    return Response(out.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="grating-gpu-timings.csv"'})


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
    field=observed_asset(BASE+"/"+case+"-field.json",vendor_index()[case]["field_sha256"],160*1024)
    if field["source_sha256"]!=record["stages"]["device"]["raw_sha256"] or field["wavelength_um"]!=[1.55]:
        raise ValueError("The signed finite-device strip field differs from the measured source.")
    return field

@router.get("/vendor/{case}/transient")
def vendor_transient(case:str):
    entries=vendor_index("transients")
    if case not in entries:raise HTTPException(404,"A measured longitudinal cut is unavailable for this case.")
    row=entries[case];field=observed_asset(BASE+"/"+case+"-transient.json",row["export_sha256"],160*1024)
    if field["kind"]!="transient" or field["source_sha256"]!=row["state_sha256"] or field["completed_steps"]!=row["completed_steps"] or field["role"]!="device":
        raise ValueError("The longitudinal cut differs from its original native device state.")
    return field
