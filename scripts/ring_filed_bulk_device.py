"""Construct and verify the fixed filed-index control from the preceding z-registration worker."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from scripts.loaded_ring_x_registration import ROOT,digest

PROTOCOL=Path("docs/verification/ring-filed-bulk-device-protocol.json")
PARENT_PROTOCOL=Path("docs/verification/ring-vertical-device-protocol.json")


def prepare(parent,data):
    original=parent/"frozen";folder=data/"frozen"
    source=json.loads((original/"vertical-manifest.json").read_bytes())
    previous=json.loads((parent/"certificate.json").read_bytes())
    if previous["frozen_sources_sha256"]!=digest(original/"vertical-manifest.json"):
        raise ValueError("Original vertical source no longer matches the certified material.")
    material=json.loads((ROOT/"docs/verification/ring-filed-bulk-registration.json").read_bytes())
    bulk=tuple(material["bulk"])
    if bulk!=(3.476558727709872,1.4440231286977714) or not material["matched_resolvable"]:
        raise ValueError("Pinned local filed-material control failed.")
    content={}
    for k,v in source["files"].items():
        f=original/k
        if digest(f)!=v:raise ValueError("Original frozen numerical source changed.")
        content[k]=f.read_bytes()
    def change(file,before,after):
        b=content[file].decode()
        if b.count(before)!=1:raise ValueError("Changed pinned worker.")
        content[file]=b.replace(before,after).encode()
    n=f"{bulk[0]}, {bulk[1]}"
    change("scripts/calibrate_loaded_ring3d.py","SILICON, OXIDE = 3.48, 1.44","SILICON, OXIDE = "+n)
    v="scripts/ring_vertical_device.py"
    change(v,str(PARENT_PROTOCOL),str(PROTOCOL))
    change(v,'    c["geometry"]["vertical_center_shift_cells"]=shift','    c["geometry"].update(silicon_index='+str(bulk[0])+',substrate_index='+str(bulk[1])+',vertical_center_shift_cells=shift)')
    content[str(PROTOCOL)]=(ROOT/PROTOCOL).read_bytes()
    content["scripts/ring_filed_bulk_device.py"]=Path(__file__).read_bytes()
    manifest=dict(parent_manifest_sha256=digest(original/"vertical-manifest.json"),bulk=bulk,files={k:hashlib.sha256(v).hexdigest() for k,v in content.items()})
    content["vertical-manifest.json"]=(json.dumps(manifest,sort_keys=True)+"\n").encode()
    for name,blob in content.items():
        dest=folder/name
        if not dest.resolve().is_relative_to(folder.resolve()):raise ValueError("Invalid member.")
        if dest.is_file():
            if dest.read_bytes()!=blob:raise ValueError("Different frozen implementation already present.")
        else:
            dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(blob)


def certify(parent,data):
    from scripts.calibrate_loaded_ring3d import disk_fractions,fingerprint,lateral_fraction,permittivity
    from scripts.ring_vertical_device import cfg,ROLES
    from scripts.ring_wall_tensor import wall_inverse
    before=json.loads((parent/"certificate.json").read_bytes());cases={}
    for role in ROLES:
        cases[role]={}
        g=cfg(role,.5)["geometry"]
        for k,n in (("original",(3.48,1.44)),("0.5",(g["silicon_index"],g["substrate_index"]))):
            model=dict(g,silicon_index=n[0],substrate_index=n[1])
            def eps(config,reference):
                return permittivity(config,reference,silicon_epsilon=n[0]**2,oxide_epsilon=n[1]**2)
            inv=wall_inverse(model,"reference" in role,disk_fractions,lateral_fraction,eps)
            sx=model["source_x"];ports=model["ports"]
            if np.any(inv[[1,3],sx]) or any(np.any(inv[[1,3],x]) for x,_,_ in ports):
                raise ValueError("Material cross terms at source or monitor.")
            row=dict(material_sha256=fingerprint(inv),port_eps_sha256=fingerprint(1/inv[[0,4,8],sx]),
                     plane_x_um=[(port[0]-model["shape"][0]/2)/24 for port in ports])
            cases[role][k]=row;del inv
        if cases[role]["original"]!=before["cases"][role]["0.5"]:
            raise ValueError("Original material could not reproduce the previous registered stack.")
        if cases[role]["original"]["material_sha256"]==cases[role]["0.5"]["material_sha256"]:
            raise ValueError("Filed bulk change did not alter the material.")
    if len({v["0.5"]["port_eps_sha256"] for v in cases.values()})!=1:raise ValueError("Source sections disagree.")
    record=dict(protocol_sha256=digest(ROOT/PROTOCOL),frozen_sources_sha256=digest(ROOT/"vertical-manifest.json"),
        previous_geometry_sha256=digest(parent/"certificate.json"),cases=cases)
    dest=data/"certificate.json"
    if dest.exists() and json.loads(dest.read_bytes())!=record:raise ValueError("Different existing preflight.")
    dest.write_text(json.dumps(record,indent=2)+"\n")


def run(parent,data):
    report=ROOT/"docs/verification/ring-vertical-device.json"
    if not report.is_file():raise ValueError("No measured original registered-device result.")
    read=json.loads(report.read_bytes())
    if not read["baseline_filed_consequence"]["conditional_gpu_followup"] or read["geometry_sha256"]!=digest(parent/"certificate.json"):
        raise ValueError("The completed device did not pass the registered remedy trigger.")
    from scripts.run_vertical_ring_campaign import run as campaign
    campaign(data)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("prepare","certify","run"))
    p.add_argument("parent",type=Path);p.add_argument("data",type=Path);a=p.parse_args()
    parent,data=a.parent.resolve(),a.data.resolve()
    if a.action=="certify" and ROOT.resolve()!=(data/"frozen").resolve():
        subprocess.run([sys.executable,"-m","scripts.ring_filed_bulk_device","certify",str(parent),str(data)],
                       cwd=data/"frozen",check=True)
    else:
        {"prepare":prepare,"certify":certify,"run":run}[a.action](parent,data)
