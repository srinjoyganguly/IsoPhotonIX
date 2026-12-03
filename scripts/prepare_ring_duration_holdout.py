"""Prepare the registered r24 duration-only retest without changing the electromagnetic update."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from scripts.loaded_ring_x_registration import ROOT,digest,key,read
from scripts.replay_registered_ring import bind_tree,certificate,put

PROTOCOL="docs/verification/ring-r24-duration-protocol.json"


def prepare(parent,data):
    parent,data=Path(parent).resolve(),Path(data).resolve()
    cert=json.loads((parent/"certificate.json").read_bytes())
    if cert!=certificate(24,"matched"):raise ValueError("Expected the physically acquired 24-cell revised wall.")
    bind_tree(parent,cert)
    primary=ROOT/"docs/verification/ring-matched-wall-r24-device.json"
    trial=json.loads(primary.read_bytes())
    if trial["all_three_peaks"][0]["qualified"] or not trial["central"]["new"]["qualified"]:
        raise ValueError("The preregistered blue-line trigger does not apply.")
    source=parent/"frozen"
    files={n:(source/n).read_bytes() for n in json.loads((source/"vertical-manifest.json").read_bytes())["files"]}
    worker="scripts/ring_vertical_device.py"
    body=files[worker].decode()
    def replace(old,fresh):
        nonlocal body
        if body.count(old)!=1:raise ValueError("Unrecognized native time/identity wrapper.")
        body=body.replace(old,fresh)
    replace("docs/verification/ring-matched-wall-r24-confirmation-protocol.json",PROTOCOL)
    replace('    c["geometry"]["vertical_center_shift_cells"]=shift','''    if role=="plus-half":
        c["duration_um_c"]=6400.
        c["name"]=key(24,role,2)
    c["geometry"]["vertical_center_shift_cells"]=shift''')
    replace('name=key(24,role);start=time.monotonic();','name=key(24,role,2 if role=="plus-half" else 1);start=time.monotonic();')
    replace('134360 if role=="plus-half" else 6296','268728 if role=="plus-half" else 6296')
    files[worker]=body.encode()
    files[PROTOCOL]=(ROOT/PROTOCOL).read_bytes()
    manifest=dict(files={k:hashlib.sha256(v).hexdigest() for k,v in files.items()},
                  parent_manifest_sha256=digest(source/"vertical-manifest.json"),duration_protocol_sha256=digest(ROOT/PROTOCOL))
    files["vertical-manifest.json"]=(json.dumps(manifest,sort_keys=True)+"\n").encode()
    for n,v in files.items():
        dest=data/"frozen"/n
        if not dest.resolve().is_relative_to((data/"frozen").resolve()):raise ValueError("Invalid source path.")
        put(dest,v)
    for p in (parent/"wall").iterdir():
        if p.is_file() and p.suffix in (".json",".npz"):put(data/"wall"/p.name,p.read_bytes())
    ref,mapped=read(parent,key(24,"plus-half"))
    if digest(mapped)!=trial["native_timings"]["plus-half"]["field_sha256"]:raise ValueError("Wrong parent physical field record.")
    with ZipFile(mapped) as z:
        arrays=[x.removesuffix(".npy") for x in z.namelist()]
    if len(arrays)!=24 or not all(v in arrays for v in ("E_midplane_snapshots","ring_Hz","projections","probe_xyz_grid")):
        raise ValueError("Re-inspect the parent state before assuming a fresh acquisition is required.")
    terminal={"terminal_E","terminal_H","pml_state"}.issubset(arrays)
    if terminal:raise ValueError("A possible native restart exists; verify its numerical state.")
    out=dict(cert,mesh=24,duration_scale=2,protocol_sha256=digest(ROOT/PROTOCOL),parent_acquisition_id=ref["native"]["performance"]["acquisition_id"],
             parent_field_sha256=digest(mapped),parent_optical_receipt_sha256=digest(primary),
             frozen_sources_sha256=digest(data/"frozen/vertical-manifest.json"))
    put(data/"certificate.json",(json.dumps(out,indent=2,allow_nan=False)+"\n").encode())
    return dict(parent_fields=arrays,parent_identity=out["parent_acquisition_id"],reusable_terminal_state=False,
                unchanged_field_solver=digest(source/"scripts/calibrate_loaded_ring3d.py")==digest(data/"frozen/scripts/calibrate_loaded_ring3d.py"),
                new_certificate_sha256=digest(data/"certificate.json"),native_device_steps=268728)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("parent",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args();record=prepare(a.parent,a.data)
    put(a.data/"restart-audit.json",(json.dumps(record,indent=2)+"\n").encode())
