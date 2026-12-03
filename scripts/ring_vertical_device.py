"""CPU certification and matched native stages for the r24 half-cell vertical ring test."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np

from scripts.loaded_ring_x_registration import ROOT,SOURCE_KEYS,configuration,digest,key,read

PROTOCOL=Path("docs/verification/ring-vertical-device-protocol.json")
ROLES=("bottom-reference","top-reference","plus-half")
BASE_SHA="72d6e742ba71a5ff2894090834aa81fb823a77a9753c238fc1a4746e19e611eb"


def prepare(base,out):
    """Rebuild a private hermetic solver from the audited original source and explicit interface shift."""
    if digest(base)!=BASE_SHA:
        raise ValueError("Unexpected baseline solver revision.")
    with ZipFile(base) as archive:
        content={n:archive.read(n) for n in archive.namelist()}
    def replace(name,old,new):
        s=content[name].decode()
        if s.count(old)!=1:raise ValueError("Frozen Yee builder changed.")
        content[name]=s.replace(old,new).encode()
    # geometry() supplies the same half-cell registration to the two memory probes.
    # Explicit g overrides allow the CPU preflight to recover the original material bit for bit.
    stage="scripts/calibrate_loaded_ring3d.py"
    replace(stage,"return dict(shape=shape, pml=round(pml*resolution)","return dict(shape=shape, vertical_center_shift_cells=.5, pml=round(pml*resolution)")
    replace(stage,"zs = (np.arange(nz)-nz/2+.5*(component==2))*dx",
            "zs = (np.arange(nz)-nz/2+.5*(component==2)-g.get('vertical_center_shift_cells',0.))*dx")
    replace("scripts/ring_wall_tensor.py","zs = (np.arange(nz) - nz / 2) * dx",
            "zs = (np.arange(nz) - nz / 2 - g.get('vertical_center_shift_cells',0.)) * dx")
    content["scripts/ring_vertical_device.py"]=Path(__file__).read_bytes()
    content[str(PROTOCOL)]=(ROOT/PROTOCOL).read_bytes()
    ids={n:hashlib.sha256(b).hexdigest() for n,b in content.items()}
    content["vertical-manifest.json"]=(json.dumps(dict(baseline_zip_sha256=BASE_SHA,files=ids),sort_keys=True)+"\n").encode()
    for name,payload in content.items():
        dest=out/name
        if not dest.resolve().is_relative_to(out.resolve()):
            raise ValueError("Invalid archive member.")
        if dest.exists() and dest.read_bytes()!=payload:
            raise ValueError("Refusing to replace an existing frozen numerical source.")
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():dest.write_bytes(payload)


def cfg(role,shift):
    c=configuration(24,role)
    c["geometry"]["vertical_center_shift_cells"]=shift
    c["vertical_registration_protocol"]=digest(ROOT/PROTOCOL)
    return c


def certify(data,baseline):
    from scripts.calibrate_loaded_ring3d import disk_fractions,fingerprint,lateral_fraction,permittivity
    from scripts.ring_wall_tensor import wall_inverse
    cases={}
    for role in ROLES:
        old,raw=read(baseline,key(24,role)); entries={}
        for shift in (0.,.5):
            c=cfg(role,shift);g=c["geometry"]
            inv=wall_inverse(g,"reference" in role,disk_fractions,lateral_fraction,permittivity)
            planes=g["ports"];sx=g["source_x"]
            if any(np.any(inv[[1,3],x]) for x in (sx,*(p[0] for p in planes))):raise ValueError("Off-diagonal port material.")
            diag=1/inv[[0,4,8],sx]
            if not shift:
                with np.load(raw) as a:
                    if not np.array_equal(diag,a["permittivity_cross_section"]):raise ValueError("Baseline native section mismatch.")
            entries[str(shift)]=dict(material_sha256=fingerprint(inv),port_eps_sha256=fingerprint(diag),
                plane_x_um=[(p[0]-g["shape"][0]/2)/24 for p in planes])
            del inv
        if entries["0.0"]["material_sha256"]!=old["native"]["material_sha256"] or entries["0.5"]["material_sha256"]==entries["0.0"]["material_sha256"]:
            raise ValueError("Base geometry or vertical shift failed.")
        cases[role]=entries
    if len({v["0.5"]["port_eps_sha256"] for v in cases.values()})!=1:raise ValueError("Vertical source and device sections differ.")
    cert=dict(protocol_sha256=digest(ROOT/PROTOCOL),frozen_sources_sha256=digest(ROOT/"vertical-manifest.json"),cases=cases)
    target=data/"certificate.json"
    if target.exists() and cert!=json.loads(target.read_bytes()):raise ValueError("Different preflight already present.")
    target.write_text(json.dumps(cert,indent=2)+"\n")


def acquire(data,role):
    from backend.adapters.fdtdx_ports_adapter import _ports_runtime
    from scripts.calibrate_loaded_ring3d import fingerprint,stage
    from scripts.curved_ring_coupler import tempfile_file
    from scripts.profile_ring_wall_memory import memory
    from scripts.reciprocal_ring_wall import fresh_admission,worker_hashes
    from scripts.ring_stage_provenance import fingerprint as worker_identity,public_fingerprint
    name=key(24,role);start=time.monotonic();c=cfg(role,.5);g=c["geometry"]
    cert=json.loads((data/"certificate.json").read_bytes())
    if cert["frozen_sources_sha256"]!=digest(ROOT/"vertical-manifest.json"):raise ValueError("Frozen worker mismatch.")
    out=data/(name+".json");raw=data/(name+".npz")
    if out.exists():
        m,_=read(data,name)
        if m["config"]!=c or m["frozen_sources_sha256"]!=cert["frozen_sources_sha256"]:raise ValueError("Different stored acquisition.")
        return
    if raw.exists():raise ValueError("Raw fields without a matching receipt.")
    gpu=_ports_runtime("gpu");target=gpu[-1]
    if target.platform!="gpu" or "NVIDIA" not in target.device_kind:raise ValueError("Explicit NVIDIA placement failed.")
    versions={k:importlib.metadata.version(k) for k in ("jax","jaxlib","fdtdx","scipy","numpy","tidy3d")}
    identity,ok=worker_identity(ROOT,gpu,versions)
    if not ok:raise ValueError("Could not identify native CUDA target and numerical environment.")
    identity["source_files"].update(worker_hashes(ROOT))
    os.environ["PHOTONICS_RING_MEMORY_PLAN"]=str(data/"fresh-memory.json")
    admission=fresh_admission(ROOT,g,target,identity)
    before=memory()
    if admission["available_at_launch_mib"]<max(9062.069,admission["required_with_reserve_mib"]):raise MemoryError("Insufficient fresh CUDA reserve.")
    frozen=None;ref_id=None
    if role=="plus-half":
        lower,p=read(data,key(24,"bottom-reference"))
        ref_id=lower["native"]["performance"]["acquisition_id"]
        with np.load(p) as a:frozen={k:a[k] for k in SOURCE_KEYS}
    fields,info=stage(gpu,g,c["duration_um_c"],"reference" in role,frozen)
    perf=info["performance"]
    errors=[]
    if info["material_sha256"]!=cert["cases"][role]["0.5"]["material_sha256"]:errors.append("changed native material")
    if fingerprint(fields["permittivity_cross_section"])!=cert["cases"][role]["0.5"]["port_eps_sha256"]:errors.append("changed native source material")
    if frozen and any(not np.array_equal(fields[k],frozen[k]) for k in SOURCE_KEYS):errors.append("different lower reference waveform")
    if perf["steps"]!=(134360 if role=="plus-half" else 6296) or perf["platform"]!="gpu" or perf["cuda_event_elapsed_seconds"]<=0:errors.append("GPU timing or integration interval")
    if info["source_switch_end_um_c"]!=g["pulse_end_um_c"] or info["ring_x_shift_cells"]!=g["ring_x_shift_cells"]:errors.append("source clock or x registration")
    with tempfile_file(raw,"wb") as f:np.savez_compressed(f,**fields)
    receipt=dict(config=c,native=info,frozen_sources_sha256=cert["frozen_sources_sha256"],certificate_sha256=digest(data/"certificate.json"),
        fresh_memory_admission=admission,pre_run_used_free_total_MiB=before,post_run_used_free_total_MiB=memory(),
        source_reference_id=ref_id,source_and_offsets_sha256={k:fingerprint(fields[k]) for k in SOURCE_KEYS},
        basis_sha256={k:fingerprint(v) for k,v in fields.items() if k.startswith(("basis_E_","basis_H_"))},versions=versions,
        worker=public_fingerprint(identity),native_port_planes_x_um=cert["cases"][role]["0.5"]["plane_x_um"],
        wall_s_through_field_export=time.monotonic()-start,arrays_sha256=digest(raw),identity_errors=errors)
    with tempfile_file(out,"w") as f:json.dump(receipt,f,indent=2,allow_nan=False)
    if errors:raise ValueError("Retained native stage failed identity checks: "+str(errors))
    print(role,perf["steps"],perf["cuda_event_elapsed_seconds"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("prepare","certify",*ROLES))
    p.add_argument("directory",type=Path);p.add_argument("--baseline",type=Path)
    a=p.parse_args();directory=a.directory.resolve();directory.mkdir(parents=True,exist_ok=True)
    if a.action=="prepare":prepare(a.baseline,directory)
    elif a.action=="certify":certify(directory,a.baseline)
    else:acquire(directory,a.action)
