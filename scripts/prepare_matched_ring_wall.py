"""Freeze an independently qualified curved-wall change against the genuine 20-cell parent."""
import argparse
import hashlib
import json
from pathlib import Path

from scripts.loaded_ring_x_registration import ROOT,digest

PROTOCOL=Path("docs/verification/ring-matched-wall-device-protocol.json")
PARENT=Path("docs/verification/ring-vertical-r20-device-protocol.json")
QUALIFICATION=Path("docs/verification/ring-matched-wall.json")


def prepare(parent,data,mesh=20):
    pre=json.loads((ROOT/QUALIFICATION).read_bytes())
    if not pre["admit_full_gpu"] or pre["constitutive_solver_sha256"]!=digest(ROOT/"scripts/matched_reciprocal_wall.py"):
        raise ValueError("Correct physical model has not passed independent field qualification.")
    source=parent/"frozen";manifest=source/"vertical-manifest.json"
    cert=json.loads((parent/"certificate.json").read_bytes())
    if mesh not in (20,24) or cert.get("mesh",24)!=mesh or cert["frozen_sources_sha256"]!=digest(manifest):
        raise ValueError("The actual measured parent for the selected mesh is required.")
    parent_protocol=PARENT if mesh==20 else Path("docs/verification/ring-vertical-device-protocol.json")
    wall_protocol=PROTOCOL if mesh==20 else Path("docs/verification/ring-matched-wall-r24-confirmation-protocol.json")
    files={}
    for name,sha in json.loads(manifest.read_bytes())["files"].items():
        raw=(source/name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=sha:raise ValueError(f"Wrong source for {name}.")
        files[name]=raw
    def replace(name,old,new):
        body=files[name].decode()
        if body.count(old)!=1:raise ValueError(f"Unexpected source at {name}.")
        files[name]=body.replace(old,new).encode()
    change="scripts/calibrate_loaded_ring3d.py"
    replace(change,"from scripts.reciprocal_ring_wall import reciprocal_links\n            links,link_info=reciprocal_links(full_inverse,1/g['silicon_index']**2,1/min(g['top_index'],g['substrate_index'])**2)",
        "from scripts.native_ring_matched_wall import certified_links\n            links,link_info=certified_links(g,full_inverse,disk_fractions,lateral_fraction,fingerprint)")
    worker="scripts/ring_vertical_device.py"
    replace(worker,str(parent_protocol),str(wall_protocol))
    replace(worker,'elif a.action=="certify":certify(directory,a.baseline)',
        'elif a.action=="certify":\n        from scripts.native_ring_matched_wall import certify as certify_wall\n        certify_wall(directory,a.baseline)')
    replace(worker,'    if perf["steps"]', '''    if role=="plus-half" and info["reciprocal_operator"]["new_links_sha256"]!=cert["cases"][role]["0.5"]["new_links_sha256"]:
        errors.append("changed prequalified reciprocal wall")
    if perf["steps"]''')
    replace("scripts/reciprocal_ring_wall.py","'scripts/grating_cuda_identity.py')",
        "'scripts/grating_cuda_identity.py','scripts/matched_reciprocal_wall.py','scripts/native_ring_matched_wall.py')")
    for name in (str(wall_protocol),str(QUALIFICATION),"scripts/matched_reciprocal_wall.py","scripts/native_ring_matched_wall.py"):
        files[name]=(ROOT/name).read_bytes()
    hashes={n:hashlib.sha256(v).hexdigest() for n,v in files.items()}
    files["vertical-manifest.json"]=(json.dumps(dict(files=hashes,parent_sha256=digest(manifest),
        qualification_sha256=digest(ROOT/QUALIFICATION)),sort_keys=True)+"\n").encode()
    root=data/"frozen"
    for name,body in files.items():
        path=root/name
        if not path.resolve().is_relative_to(root.resolve()):raise ValueError("Invalid source destination.")
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists() and path.read_bytes()!=body:raise ValueError("Conflicting frozen source.")
        if not path.exists():path.write_bytes(body)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("parent",type=Path);p.add_argument("data",type=Path)
    p.add_argument("--mesh",type=int,choices=(20,24),default=20)
    a=p.parse_args();prepare(a.parent.resolve(),a.data.resolve(),a.mesh)
