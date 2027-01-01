"""Audit a restored r28 trajectory separately from an uninterrupted confirmation."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from scripts import review_quarter01 as check
from scripts.review_quarter01 import digest,key,record,read,require,ROLES

PROTOCOL=check.spec.PLAN.with_name("ring-quarter01-recovery.md")
PREFIX="c279c1c33da9e516b5eb52ccf6a0c65ae97472fef4eec56eb5366595f851d318"
YEE="859e0bc3ab1d4ce7ec211fe04bc7e1cadc88a3cca1170cdfd9b15f6bb93d2bdc"


def compare_arrays(a,b):
    require(len(a.files)==len(b.files)==len(set(a.files)) and set(a.files)==set(b.files),"members")
    differences=[]
    hashes={}
    for k in sorted(a.files):
        x,y=a[k],b[k]
        if x.shape!=y.shape or x.dtype!=y.dtype or x.tobytes()!=y.tobytes():
            differences.append(k)
        hashes[k]=[x.dtype.str,x.shape,hashlib.sha256(x.tobytes()).hexdigest()]
    return dict(count=len(hashes),mismatched=differences,original=hashes)


def interrupted(data,home,prefix):
    require(digest(prefix)==PREFIX,"different interrupted prefix")
    pilot=record(prefix)
    audit=check.audit(data,home,28)
    manifest=record(home/"restart/resume.json")
    require(pilot["state_sha256"]==YEE and pilot["end"]==55296 and len(pilot["windows"])==3
            and pilot["windows"]==manifest["windows"][:3] and pilot["binding"]==manifest["binding"]
            and audit["restart"]["resumed_at_sample"]*9==55296,"unexpected continuation")
    lost=[k for k,v in audit["logs"].items() if "code" in v and v["code"] is None]
    require(len(lost)==1 and lost[0].startswith("r28-plus-half-t1-")
            and "checkpoint 55296" in (home/lost[0]).read_text(),"missing interruption witness")
    return dict(admissible=False,reason="No terminal board record",lost=lost[0],logs=audit["logs"],
                memory=digest(home/"fresh-memory.json"),restart=audit["restart"],timing=audit["timing"])


def compare(data,prefix):
    archived=data/"ring-quarter01-interrupted"/"28"
    home=data/"ring-quarter01"/"28"
    before=interrupted(data,archived,prefix)
    after=check.audit(data,home,28)
    require(digest(home/"certificate.json")==digest(archived/"certificate.json")
            and before["memory"]!=digest(home/"fresh-memory.json")
            and after["restart"]["resumed_at_sample"]==0,"non-independent confirmation")
    for log in after["logs"].values():
        if "code" in log:
            require(log["code"]==0 and log["samples"]>0,"Missing board measurements")
    identities=[v["acquisition_id"] for x in (before,after) for v in x["timing"].values()]
    require(len(set(identities))==len(identities)==10,"Repeated identity")
    arms={}
    for role in ROLES:
        label=key(28,role)
        past,a=read(archived,label)
        clean,b=read(home,label)
        for name in ("config","versions","source_and_offsets_sha256","basis_sha256",
                     "frozen_sources_sha256","certificate_sha256","native_port_planes_x_um"):
            require(past[name]==clean[name],name)
        for name in ("material_sha256","time_steps","time_step_um_c"):
            require(past["native"][name]==clean["native"][name],name)
        with np.load(a,allow_pickle=False) as one, np.load(b,allow_pickle=False) as two:
            arms[role]=compare_arrays(one,two)
    return dict(protocol=digest(PROTOCOL),code=digest(__file__),prefix=PREFIX,interrupted=before,
                confirmation={k:v["acquisition_id"] for k,v in after["timing"].items()},
                fields=arms,equivalent=all(not v["mismatched"] for v in arms.values()))


if __name__=="__main__":
    data,prefix,out=map(Path,sys.argv[1:])
    result=compare(data,prefix)
    with out.open("xb") as f:
        f.write(gzip.compress(json.dumps(result,sort_keys=True,allow_nan=False).encode(),mtime=0))
    for k,v in result["fields"].items():
        print(k,v["count"],v["mismatched"])
    require(result["equivalent"],"Interrupted and confirmed trajectories differ")
