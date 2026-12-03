"""Adapt only checkpoint, mesh and conserved-clock checks of the certified r24 acquisition wrapper for r20."""
import argparse
import hashlib
import json
from pathlib import Path

from scripts.loaded_ring_x_registration import ROOT,digest

PRIOR=Path("docs/verification/ring-vertical-device-protocol.json")
PROTOCOL=Path("docs/verification/ring-vertical-r20-device-protocol.json")


def prepare(parent,data):
    frozen=parent/"frozen";new=data/"frozen"
    prior=json.loads((frozen/"vertical-manifest.json").read_bytes())
    certificate=json.loads((parent/"certificate.json").read_bytes())
    if digest(frozen/"vertical-manifest.json")!=certificate["frozen_sources_sha256"]:
        raise ValueError("Archived native parent no longer matches its certificate.")
    files={}
    for name,sha in prior["files"].items():
        src=frozen/name
        if digest(src)!=sha:raise ValueError("Archived parent source changed.")
        files[name]=src.read_bytes()
    stage="scripts/ring_vertical_device.py";body=files[stage].decode()
    changes={
        "for the r24 half-cell":"for the r20 half-cell",
        str(PRIOR):str(PROTOCOL),"configuration(24,role)":"configuration(20,role)",
        "key(24,role)":"key(20,role)",'key(24,"bottom-reference")':'key(20,"bottom-reference")',
        'g["shape"][0]/2)/24':'g["shape"][0]/2)/20',
        '134360 if role=="plus-half" else 6296':'111966 if role=="plus-half" else 5244',
        'max(9062.069,admission["required_with_reserve_mib"])':'admission["required_with_reserve_mib"]',
        'cert=dict(protocol_sha256=':'cert=dict(mesh=20,protocol_sha256=',
    }
    for before,after in changes.items():
        expected=2 if before=="key(24,role)" else 1
        if body.count(before)!=expected:raise ValueError("Parent mesh wrapper changed at "+before)
        body=body.replace(before,after)
    files[stage]=body.encode()
    files[str(PROTOCOL)]=(ROOT/PROTOCOL).read_bytes()
    manifest=dict(parent_manifest_sha256=digest(frozen/"vertical-manifest.json"),fixed_material_core=3.48,
        fixed_material_oxide=1.44,mesh=20,files={k:hashlib.sha256(v).hexdigest() for k,v in files.items()})
    files["vertical-manifest.json"]=(json.dumps(manifest,sort_keys=True)+"\n").encode()
    for name,blob in files.items():
        out=new/name
        if not out.resolve().is_relative_to(new.resolve()):raise ValueError("Invalid archive path.")
        if out.exists() and out.read_bytes()!=blob:raise ValueError("Different frozen numerical data already exist.")
        out.parent.mkdir(parents=True,exist_ok=True)
        if not out.exists():out.write_bytes(blob)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("parent",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args();prepare(a.parent.resolve(),a.data.resolve())
