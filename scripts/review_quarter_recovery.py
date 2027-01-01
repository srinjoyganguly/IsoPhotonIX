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


def compare_npz(a,b):
    with np.load(a,allow_pickle=False) as one, np.load(b,allow_pickle=False) as two:
        return compare_arrays(one,two)


def windows(home):
    manifest=record(home/"restart/resume.json")
    pilot=record(home/"restart/pilot.json")
    b=manifest["binding"]
    check.old.state.validate(manifest,b)
    lower=read(home,key(28,ROLES[0]))[0]
    require(b["source"]==dict(certificate=digest(home/"certificate.json"),versions=lower["versions"],
                              source=lower["frozen_sources_sha256"],lower=lower["arrays_sha256"])
            and b["samples"]==17417 and b["stride"]==9 and b["chunk"]==16 and b["interval"]==2048
            and b["device"]=="cuda:0" and b["model"]==lower["native"]["performance"]["device_kind"]
            and pilot["source"]==b and pilot["observations"]==manifest["windows"][0]["sha256"]
            and pilot["step"]==18432 and pilot["extra_steps"]==144
            and pilot["direct"]==pilot["reloaded"] and len(pilot["direct"])==6,"missing pilot")
    for row in manifest["windows"]:
        require(row["sha256"]==digest(home/"restart"/row["file"]),"signed observation digest")
    require(manifest["state_sha256"]==digest(home/"restart"/manifest["state_file"]),"wrong state")
    return manifest,pilot["direct"]


def same_stage(home,clean,role):
    label=key(28,role)
    past,a=read(home,label)
    control,b=read(clean,label)
    for name in ("config","versions","source_and_offsets_sha256","basis_sha256","native_port_planes_x_um"):
        require(past[name]==control[name],name)
    for name in ("material_sha256","time_steps","time_step_um_c","source_switch_end_um_c","ring_x_shift_cells"):
        require(past["native"][name]==control["native"][name],name)
    p=past["native"]["performance"]
    c=control["native"]["performance"]
    for name in ("platform","device","device_kind","steps","cells","grid_shape","spacing_um","dt_seconds"):
        require(p[name]==c[name],name)
    a1=past["fresh_memory_admission"]
    budget=home/"fresh-memory.json"
    require(a1["budget_sha256"]==digest(budget) and a1["available_at_launch_mib"]>=a1["required_with_reserve_mib"]>0
            and np.isclose(a1["required_with_reserve_mib"],check.threshold(record(budget)),rtol=1e-12,atol=0)
            and p["device"]==a1["selected_device"] and p["device_kind"]==a1["device_kind"]
            and min(p["synchronized_step_seconds"],p["cuda_event_elapsed_seconds"])>0
            and past["certificate_sha256"]==digest(home/"certificate.json")
            and past["frozen_sources_sha256"]==digest(home/"frozen/vertical-manifest.json"),
            "uncertified propagation")
    tele,=home.glob(label+"-*.telemetry.json")
    require(record(tele)["stage_sha256"]==digest(home/(label+".json")) and
            record(tele)["returncode"]==0,"unsigned stage logs")
    if role==ROLES[-1]:
        lower=read(home,key(28,ROLES[0]))[0]
        require(past["source_reference_id"]==lower["native"]["performance"]["acquisition_id"]
                and past["native"]["reciprocal_operator"]["new_links_sha256"]==
                    control["native"]["reciprocal_operator"]["new_links_sha256"],"changed input")
    return p["acquisition_id"],compare_npz(a,b)


def memory_ids(home):
    m=record(home/"fresh-memory.json")
    require(m["admitted_at_measurement"] and (m["baseline_mesh"],m["candidate_mesh"])==(24,28)
            and check.threshold(m)>0,"memory admission")
    ids=[]
    for role in ("reference","device"):
        v=m["roles"][role]
        flags=v["memory_identity"]["allocator_flags"]
        p=v["performance"]
        require(flags["XLA_PYTHON_CLIENT_PREALLOCATE"]=="false" and flags["XLA_CLIENT_MEM_FRACTION"]=="0.375"
                and p["platform"]=="gpu" and p["device"]=="cuda:0" and p["cuda_event_elapsed_seconds"]>0,
                "allocator or device")
        ids.append(p["acquisition_id"])
    return ids


def interrupted(data,home,prefix):
    require(digest(prefix)==digest(home/"restart/resume.json")==PREFIX,"different interrupted prefix")
    manifest,_=windows(home)
    require(manifest["state_sha256"]==YEE and manifest["end"]==55296 and len(manifest["windows"])==3
            and not any(home.glob(key(28,ROLES[-1])+".*")),"unexpected continuation")
    for name,body in check.spec.sources(data,28).items():
        require((home/"frozen"/name).read_bytes()==body,"changed worker")
    logs=check.inspect_log(home,28,True)
    lost,=[k for k,v in logs.items() if "code" in v and v["code"] is None]
    oom,=[k for k,v in logs.items() if v["allocation_errors"]]
    require(lost.startswith("r28-plus-half-t1-") and "checkpoint 55296" in (home/lost).read_text()
            and oom.startswith("r28-plus-half-t1-") and logs[oom]["code"]==1 and
            "858256384" in (home/oom).read_text(),"interruption or failed allocation missing")
    return dict(admissible=False,reason="No terminal board record. Out of memory on fresh-process advance.",
                lost=lost,failed_restart=oom,logs=logs,memory=digest(home/"fresh-memory.json"),
                state=YEE,prefix=PREFIX,protocol=digest(PROTOCOL))


def diagnostic(home,manifest):
    pause=record(home/"pause.json")
    tag,=home.glob("pause-*.telemetry.json")
    tele=record(tag)
    samples=np.array(tele["samples"],float)
    text=tag.with_suffix("").with_suffix(".log").read_text()
    continuation=record(home/"continuation.json")
    prefix=record(home/"prefix.json")
    check.old.state.validate(prefix,manifest["binding"])
    require(continuation["pause"]==digest(home/"pause.json")
            and continuation["prefix"]==pause["manifest"]==digest(home/"prefix.json")
            and continuation["memory"]==digest(home/"fresh-memory.json")
            and prefix["end"]==pause["step"]==55296 and prefix["windows"]==manifest["windows"][:3]
            and pause["pilot"]==digest(home/"restart/pilot.json") and tele["returncode"]==0
            and samples.ndim==2 and samples.shape[1]==7 and len(samples)>0
            and np.isfinite(samples[:,[0,1,2,5]]).all() and (np.diff(samples[:,0])>0).all()
            and tele["stage_sha256"]==digest(home/"pause.json") and "checkpoint 55296" in text
            and all(s not in text.lower() for s in check.old.FORBIDDEN),"incomplete pause")
    logs=check.inspect_log(home,28,False)
    require(all(k.get("code",0)==0 for k in logs.values()),"failed resumed run")
    m,path=read(home,key(28,ROLES[-1]))
    with np.load(path,allow_pickle=False) as raw:
        restart=check.restart(home,m,raw)
        require(len(raw["time_um_c"])==17417,"wrong duration")
    require(restart["resumed_at_sample"]==6144,"did not resume from registered instant")
    return dict(pause=pause,continuation=continuation,telemetry=digest(tag),samples=len(samples),
                logs=logs,restart=restart,timing=check.performance(home))


def compare(data,prefix,cold=False):
    from scripts import cold01
    control,diagnostic_home=cold01.pair(data)
    home=diagnostic_home if cold else data/"ring-quarter01-interrupted/28"
    clean=check.audit(data,control,28)
    require(all(k.get("code",0)==0 for k in clean["logs"].values()) and
            clean["restart"]["resumed_at_sample"]==0,"no independent confirmation")
    if cold:
        cold01.verify(data)
    else:
        require(digest(home/"certificate.json")==clean["certificate"],"changed experiment")
    m,signature=windows(home)
    truth,standard=windows(control)
    before=diagnostic(home,m) if cold else interrupted(data,home,prefix)
    roles=ROLES if cold else ROLES[:2]
    ids=memory_ids(home)
    fields={}
    for role in roles:
        identity,fields[role]=same_stage(home,control,role)
        ids.append(identity)
    initial=before["pause"]["id"] if cold else m["windows"][0]["performance"]["acquisition"]
    for j,w in enumerate(m["windows"]):
        label=w["file"]
        require(label==truth["windows"][j]["file"] and
                w["performance"]["acquisition"]==(initial if j<3 else ids[-1]),"wrong segment")
        fields[label]=compare_npz(home/"restart"/label,control/"restart"/label)
    ids.append(initial)
    if cold:
        require(len(m["windows"])==len(truth["windows"])==8,"incomplete resume")
        # Include the last full Yee checkpoint, in addition to all signed observables.
        fields["last_state"]=compare_npz(home/"restart"/m["state_file"],control/"restart"/truth["state_file"])
    primary=[v["acquisition_id"] for v in clean["timing"].values()]
    require(len(set(primary+ids))==(11 if cold else 10) and all(primary+ids),"shared acquisition")
    match=signature==standard and all(not v["mismatched"] for v in fields.values())
    return dict(protocol=digest(cold01.PLAN),code=digest(__file__),driver=digest(cold01.__file__),
                comparison="deliberate cold process boundary" if cold else "interrupted prefix only",
                trial=before,confirmation=primary,identities=ids,fields=fields,pilot_match=signature==standard,
                observed_arrays_match=match,full_recovery_trial_pass=cold and match)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prefix",type=Path)
    mode.add_argument("--cold",action="store_true")
    args=parser.parse_args()
    result=compare(args.data.resolve(),args.prefix,args.cold)
    with args.output.open("xb") as f:
        f.write(gzip.compress(json.dumps(result,sort_keys=True,allow_nan=False).encode(),mtime=0))
    for k,v in result["fields"].items():
        print(k,v["count"],v["mismatched"])
    require(result["observed_arrays_match"],"observed arrays differ")
