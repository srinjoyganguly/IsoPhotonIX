"""Isolate measured bulk-index changes on the physically translated discrete cross-section."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.audit_ring_filed_mode import FSP_SHA, coordinates, numeric, verified
from scripts.loaded_ring_x_registration import ROOT, digest
from scripts.ring_vertical_registration import case


def run(data, project):
    folder=ROOT/"docs"/"verification"
    file=verified(project,FSP_SHA)
    y=coordinates(file)[0]
    eps=[numeric(file,"index "+a+"Comp")**2 for a in ("x","y","z")]
    bulk=(float(np.sqrt(max(e.max() for e in eps))),float(np.sqrt(eps[0][len(y)//2,0])))
    filed=json.loads((folder/"ring-filed-mode.json").read_bytes())
    if bulk!=(filed["native_core_n"],filed["native_substrate_n"]):
        raise ValueError("Filed bulk extraction changed.")
    vertical=json.loads((folder/"ring-vertical-registration.json").read_bytes())
    budget=json.loads((folder/"ring-detuning-budget.json").read_bytes())
    peak=budget["peaks"]["vendor"]["peaks_um"][1]
    ng=[v["loaded_group_index"] for k in ("vendor","r24-plus-half-t1") for v in budget["peaks"][k]["slopes"]]
    results={}
    for mesh in (20,24):
        branches={};shifts=[];tracked=True
        for crop in (1.45,1.65):
            orig=vertical["cases"][f"r{mesh}_crop{crop}"]["filed_registration"]
            v=case(data,file,mesh,filed["wave_um"],.5,crop,bulk=bulk)
            if v["source_field_sha256"]!=orig["source_field_sha256"]:raise ValueError("Reference fields changed.")
            d={"straight":v["straight"]["full"]-orig["straight"]["full"]}
            for sign in ("-1","1"):
                a,b=orig["curved"][sign],v["curved"][sign]
                tracked &= a["tracked"] and b["tracked"]
                d[sign]=b["mode"]["neff"]-a["mode"]["neff"]
                shifts.extend(1000*peak*d[sign]/n for n in ng)
            branches[str(crop)]=dict(filed_bulk=v,delta_neff=d)
        ds=[v["delta_neff"] for v in branches.values()]
        orient=max(abs(d["1"]-d["-1"]) for d in ds)
        spread=max(abs(ds[0][k]-ds[1][k]) for k in ds[0])
        results[str(mesh)]=dict(crops=branches,orientation_spread=orient,crop_spread=spread,
            qualified=bool(tracked and orient<=.002 and spread<=.0008 and min(shifts)*max(shifts)>0 and min(abs(s) for s in shifts)>=.50),
            conditional_shift_nm=[min(shifts),max(shifts)])
    r=[v["conditional_shift_nm"] for v in results.values()]
    return dict(protocol_sha256=digest(folder/"ring-filed-bulk-registration-protocol.json"),source_sha256=digest(Path(__file__)),
        cross_section_implementation_sha256=digest(ROOT/"scripts"/"ring_vertical_registration.py"),filed_sha256=FSP_SHA,
        reference_sha256=digest(folder/"ring-vertical-registration.json"),wave_um=filed["wave_um"],bulk=bulk,meshes=results,
        matched_resolvable=bool(all(v["qualified"] for v in results.values()) and r[0][0]*r[1][0]>0),
        method="Direct fixed-bulk change at the measured half-cell material registration, sampled using the same two native cross-sections, both signed ideal bends and the four empirical loaded group slopes. No dispersive 3D equivalence is implied.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("project",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.data,a.project),separators=(",",":"),allow_nan=False)+"\n")
