"""Controlled process boundary, with the original Maxwell update and problem."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts import prepare_quarter01 as main
from scripts.calibrate_layout_ports3d import gpu_lock_path
from scripts.review_quarter01 import digest,key,record,require,ROLES
from scripts.run_ring_direction_campaign import observed_run

PLAN=main.PLAN.with_name("ring-quarter01-cold.md")
SPLIT=55296
RELEASE="        arrays=state[1]  # Release aliases of the replaced template on a cold restore."
BOUNDARY="""            if first+chunk==6144 and os.environ.get("RING_COLD_BOUNDARY")=="yes":
                from scripts.metric_native_checkpoint import durable_json,sha
                p=resume.root.parent/"pause.json"
                if int(state[0])!=55296 or resume.start or p.exists():
                    raise ValueError("Unexpected process boundary")
                durable_json(p,dict(step=55296,manifest=sha(resume.file),pilot=resume.proof(),
                                    pid=os.getpid(),id=timer.stage_id))
                raise SystemExit(0)"""


def sources(data):
    files=main.sources(data,28)
    manifest=json.loads(files["vertical-manifest.json"])
    name=main.base.STAGE
    code=files[name].decode()
    for anchor,extra in (("        state=resume.begin(state)",RELEASE),
                         ("            state=resume.close_window(state,(traces,probes,snapshots,snapshot_times),compiled[chunk],links)",BOUNDARY)):
        if code.count(anchor+"\n")!=1:
            raise ValueError("Unknown restart layout")
        code=code.replace(anchor+"\n",anchor+"\n"+extra+"\n")
    compile(code,name,"exec")
    files[name]=code.encode()
    manifest["files"][name]=hashlib.sha256(files[name]).hexdigest()
    manifest["cold_plan"]=digest(PLAN)
    manifest["cold_driver"]=digest(Path(__file__))
    files["vertical-manifest.json"]=(json.dumps(manifest,sort_keys=True)+"\n").encode()
    return files


def pair(data):
    return data/"ring-quarter01/28",data/"ring-cold01/28"


def verify(data):
    a,b=pair(data)
    main.verify_ports(data,28)
    old=record(a/"certificate.json")
    new=record(b/"certificate.json")
    main.base.bind_tree(b,new)
    require(new==dict(old,frozen_sources_sha256=digest(b/"frozen/vertical-manifest.json")),"changed physics")
    for role in ROLES:
        name=role+"-port.npz"
        require(digest(a/name)==digest(b/name),"changed source aperture")
    for name,body in sources(data).items():
        require((b/"frozen"/name).read_bytes()==body,"cold worker")
    return digest(b/"certificate.json")


def prepare(data):
    _,home=pair(data)
    frozen=home/"frozen"
    for name,body in sources(data).items():
        path=frozen/name
        require(path.resolve()==path and path.is_relative_to(frozen),"redirected numerical input")
        main.base.put(path,body)
    env=dict(os.environ,PYTHONPATH=str(frozen),CUDA_VISIBLE_DEVICES="",JAX_PLATFORMS="cpu")
    subprocess.run([sys.executable,"-B","-m","scripts.ring_r28_geometry",str(home)],cwd=frozen,env=env,check=True)
    print(verify(data))


def check_pause(home):
    from scripts import ring_grid_state as state
    restart=home/"restart"
    pilot=record(restart/"pilot.json")
    path=restart/"resume.json"
    pause=record(home/"pause.json")
    tag,=(f for f in home.glob("pause-*.telemetry.json") if record(f)["stage_sha256"]==digest(home/"pause.json"))
    tele=record(tag)
    require(tele["returncode"]==0 and tele["samples"] and pause["pilot"]==digest(restart/"pilot.json")
            and pilot["direct"] and pilot["direct"]==pilot["reloaded"] and digest(path)==pause["manifest"],
            "incomplete pilot or telemetry")
    marker=record(path)
    state.validate(marker,marker["binding"])
    require(marker["end"]==pause["step"]==SPLIT and len(marker["windows"])==3
            and marker["binding"]["source"]["certificate"]==digest(home/"certificate.json")
            and marker["state_sha256"]==digest(restart/marker["state_file"])
            and {w["performance"]["acquisition"] for w in marker["windows"]}=={pause["id"]},"cold prefix")
    for w in marker["windows"]:
        require(digest(restart/w["file"])==w["sha256"],"changed observation prefix")
    return pause


def prerequisite(data):
    from scripts import review_quarter01 as review
    home,_=pair(data)
    primary=review.audit(data,home,28)
    require(primary["restart"]["resumed_at_sample"]==0 and
            all(s.get("code",0)==0 for s in primary["logs"].values()),"missing clean reference")
    static=main.ROOT/"docs/verification/ring-matched-wall.json"
    require(digest(static)==record(home/"certificate.json")["static_qualification_sha256"]
            and record(static)["admit_full_gpu"],"unqualified wall")
    report=main.ROOT/"docs/verification/ring-matched-wall-r24-device.json"
    parent=record(report)
    extended=record(report.with_name("ring-r24-duration.json"))["duration_only_test"]
    clean=parent["matched_wall_comparison"]["source_and_basis_verification"]
    require(all(v["identical_source"] and v["identical_basis"] for v in clean.values())
            and parent["native_stability"]["usable_spectrum"] and not parent["temporal_extension_trigger"]
            and (all(p["qualified"] for p in parent["all_three_peaks"]) or
                 (extended["parent_optical_receipt_sha256"]==digest(report) and extended["all_physical_time_checks_pass"])),
            "missing independent r24 verification")


def acquire(data,resuming):
    from scripts.loaded_ring_x_registration import read
    from scripts.metric_native_checkpoint import durable_json
    _,home=pair(data)
    frozen=home/"frozen"
    memory=home/"fresh-memory.json"
    prefix=home/"prefix.json"
    require(os.environ.get("XLA_CLIENT_MEM_FRACTION")=="0.375" and
            os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE")=="false" and
            Path(os.environ["PHOTONICS_GPU_LOCK"]).is_absolute() and
            not os.environ.get("CUDA_VISIBLE_DEVICES"),"allocator, backend or lock")
    env=dict(os.environ,PYTHONPATH=str(frozen),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
             ISOPHOTONIX_RING_LINK_DIRECTORY=str(home/"wall"))
    env.pop("JAX_PLATFORMS",None)
    env.pop("RING_COLD_BOUNDARY",None)
    with gpu_lock_path().open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prerequisite(data)
        certificate=verify(data)
        if resuming:
            pause=check_pause(home)
            require(digest(prefix)==pause["manifest"] and memory.is_file() and
                    not (home/"continuation.json").exists(),"missing prefix or attempted restart")
            durable_json(home/"continuation.json",dict(driver=os.getpid(),start=time.time_ns(),
                         pause=digest(home/"pause.json"),prefix=digest(prefix),memory=digest(memory)))
        else:
            require(not any(home.glob("*.log")) and not memory.exists() and not (home/"restart").exists()
                    and not prefix.exists(),"expected a new diagnostic")
            command=[sys.executable,"scripts/profile_ring_wall_memory.py","--source",str(frozen),
                     "--vendor","lumerical","--base-mesh","24","--candidate-mesh","28",
                     "--model","reciprocal-wall","--output",str(memory)]
            with (home/f"memory-{time.time_ns()}.log").open("x") as stream:
                subprocess.run(command,cwd=frozen,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        for role in ROLES:
            label=key(28,role)
            stage=home/(label+".json")
            if resuming and role!=ROLES[-1]:
                require(read(home,label)[0]["certificate_sha256"]==certificate,"changed reference")
                continue
            require(not stage.exists() and not stage.with_suffix(".npz").exists(),"refusing to replace fields")
            stop=not resuming and role==ROLES[-1]
            if stop:
                env["RING_COLD_BOUNDARY"]="yes"
            log=home/f"{'pause' if stop else label}-{time.time_ns()}.log"
            with log.open("x") as stream:
                observed_run([sys.executable,"-m","scripts.ring_vertical_device",role,str(home)],frozen,
                             env,stream,log.with_suffix(".telemetry.json"),home/"pause.json" if stop else stage)
            if stop:
                check_pause(home)
                durable_json(prefix,record(home/"restart/resume.json"))
                require(digest(prefix)==digest(home/"restart/resume.json"),"manifest copy")
                print("paused",digest(prefix),flush=True)
            else:
                receipt,_=read(home,label)
                require(receipt["certificate_sha256"]==certificate,"wrong physical witness")
                print(label,receipt["native"]["performance"]["acquisition_id"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    action=parser.add_mutually_exclusive_group()
    action.add_argument("--pause",action="store_true")
    action.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    data=args.data.resolve()
    if args.pause or args.resume:
        acquire(data,args.resume)
    else:
        prepare(data)
