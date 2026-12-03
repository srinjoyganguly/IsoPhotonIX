"""Freeze an independent finer r28 ring, using only the public r24 numerical source."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts.loaded_ring_x_registration import ROOT, digest
from scripts.replay_registered_ring import bind_tree, certificate, put

PROTOCOL="docs/verification/ring-r28-independent-protocol.json"


def prepare(parent,data):
    parent,data=Path(parent).resolve(),Path(data).resolve()
    source=parent/"frozen"
    cert=json.loads((parent/"certificate.json").read_bytes())
    if cert!=certificate(24,"matched"):raise ValueError("The actual public r24 constitutive source is required.")
    bind_tree(parent,cert)
    files={n:(source/n).read_bytes() for n in json.loads((source/"vertical-manifest.json").read_bytes())["files"]}
    def replace(name,a,b,count=1):
        body=files[name].decode()
        if body.count(a)!=count:raise ValueError(f"Missing registered source expression in {name}.")
        files[name]=body.replace(a,b).encode()
    worker="scripts/ring_vertical_device.py"
    replace(worker,"r24 half-cell vertical ring test","independent r28 finite-height ring test")
    replace(worker,"docs/verification/ring-matched-wall-r24-confirmation-protocol.json",PROTOCOL)
    replace(worker,"    c=configuration(24,role)", "    from scripts.ring_r28_geometry import configuration as at28\n    c=at28(role)")
    replace(worker,"key(24,role)","key(28,role)",2)
    replace(worker,'key(24,"bottom-reference")','key(28,"bottom-reference")')
    replace(worker,'g["shape"][0]/2)/24','g["shape"][0]/2)/28')
    replace(worker,'134360 if role=="plus-half" else 6296','156753 if role=="plus-half" else 7344')
    replace(worker,'max(9062.069,admission["required_with_reserve_mib"])','admission["required_with_reserve_mib"]')
    replace(worker,'from scripts.native_ring_matched_wall import certify as certify_wall\n        certify_wall(directory,a.baseline)',
            'from scripts.ring_r28_geometry import certify as certify_wall\n        certify_wall(directory)')
    replace("scripts/loaded_ring_x_registration.py","if mesh not in (20,24) or role not in ROLES", "if mesh not in (20,24,28) or role not in ROLES")
    memory="scripts/profile_ring_wall_memory.py"
    replace(memory,"choices=(16,20)","choices=(16,20,24)")
    replace(memory,"choices=(20,24))","choices=(20,24,28))")
    replace("scripts/reciprocal_ring_wall.py","'scripts/native_ring_matched_wall.py')",
            "'scripts/native_ring_matched_wall.py','scripts/ring_r28_geometry.py')")
    for name in (PROTOCOL,"scripts/ring_r28_geometry.py"):
        files[name]=(ROOT/name).read_bytes()
    manifest=dict(files={k:hashlib.sha256(v).hexdigest() for k,v in files.items()},
                  parent_manifest_sha256=digest(source/"vertical-manifest.json"),protocol_sha256=digest(ROOT/PROTOCOL))
    files["vertical-manifest.json"]=(json.dumps(manifest,sort_keys=True)+"\n").encode()
    for name,payload in files.items():
        target=data/"frozen"/name
        if not target.resolve().is_relative_to((data/"frozen").resolve()):raise ValueError("Invalid frozen member.")
        put(target,payload)
    env=dict(os.environ,PYTHONPATH=str(data/"frozen"),PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    subprocess.run([sys.executable,"-m","scripts.ring_r28_geometry",str(data)],cwd=data/"frozen",env=env,check=True)
    return json.loads((data/"certificate.json").read_bytes())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent",type=Path);p.add_argument("data",type=Path)
    args=p.parse_args()
    print(prepare(args.parent,args.data)["cases"]["plus-half"]["0.5"]["new_links_sha256"])
