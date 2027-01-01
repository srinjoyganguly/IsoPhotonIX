"""Reconcile both allocation histories with the native beam study. Run after review_span01."""
import argparse
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np

PLAN="8938ca2e14d965a519d6d5059f6787bef8330b5015923526182f01262c3bb9ad"
DIR=Path(__file__).resolve().parent
FAIL=re.compile(r"failed to allocate|out[ _]of[ _]memory|resource_exhausted|CUDA_ERROR|"
                r"allocation failed|\bOOM\b|Traceback \(most recent call last\)|"
                r"cudaErrorMemoryAllocation|cudaMalloc\w*\s+failed|failed to alloc\b|"
                r"bad_alloc\b|alloc_failed|insufficient memory|cannot allocate memory",re.I)
STEPS=re.compile(r"^Saved native step (\d+)/(\d+) with ([0-9.]+) s synchronized propagation\.$",re.M)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def require(valid,note):
    if not valid:
        raise ValueError(note)


def signals(log,timing,stages,diagnostic=False):
    errors=[line for line in log.splitlines() if FAIL.search(line)]
    require(diagnostic or not errors,"Allocation or execution failed")
    require(re.findall(r"Exit status: (\d+)",timing)==["0"],"Incomplete process timing")
    expected=[(str(row["end"]),str(horizon),f'{row["performance"]["synchronized_step_seconds"]:.3f}')
              for row,horizon in stages]
    require(STEPS.findall(log)==expected,"Native checkpoint log changed")
    return errors


def monitor(logs,base,name,host,batch,stages,diagnostic):
    stem=logs/(name+"-gpu-"+base+"-"+batch)
    files={k:stem.with_suffix("."+k) for k in ("log","time","rest","board")}
    require(all(p.is_file() and not p.is_symlink() and p.stat().st_size for p in files.values()),"Missing logs")
    log,timing,rest,board=[p.read_text() for p in files.values()]
    args=f" {name} {base}-{batch} -m scripts.run_span01 "
    require(args in timing and f' {name} --host-sha {host} --windows {batch.split("-")[-1]}"' in timing,
            "Different command or CPU certificate")
    errors=signals(log,timing,stages,diagnostic)
    rows=[line.split(", ") for line in board.splitlines()]
    def instant(x):
        return datetime.strptime(x,"%Y/%m/%d %H:%M:%S.%f").timestamp()
    started=datetime.strptime(rest[:19],"%Y-%m-%d %H:%M:%S").timestamp()
    stamps=np.array([started,*[instant(row[0]) for row in rows],files["time"].stat().st_mtime])
    telemetry=np.array([list(map(float,row[1:])) for row in rows])
    require(len(rows)>0 and telemetry.shape==(len(rows),6) and np.isfinite(telemetry).all()
            and min(np.diff(stamps))>=-1,"Board timestamps or readings changed")
    pauses=[float(row.split()[4]) for row in rest.splitlines() if re.match(r"^.{19} \d+ \d+ ",row)]
    return dict(logs={key:sha(p) for key,p in files.items()},failures=errors,readings=len(rows),
                sampled_C=float(telemetry[:,0].max()),sampled_MiB=int(telemetry[:,1].max()),
                largest_gap_s=float(np.diff(stamps).max()),rests=len(pauses),pause_s=sum(pauses),
                maximum_rss_KiB=int(re.search(r"Maximum resident set size \(kbytes\): (\d+)",timing)[1]))


def reconcile(clk,expected,elapsed,log,name,role):
    require(clk==expected and clk["acquisition_id"] and type(elapsed) in (int,float)
            and np.isfinite(elapsed) and elapsed>0 and elapsed==clk["wall_seconds"],
            "Inconsistent role clock")
    lines=re.findall(r"^.* process seconds .*$",log,re.M)
    require(lines==[f'{name} {role} end {clk["steps"]} process seconds {elapsed}'],
            "Missing or different launcher time")


def acquisition(path,logs,name,tag,report):
    from scripts.review_span01 import control, job
    folder=path/name
    host=sha(path/(name+".json"))
    require(host==report["host"][name],"CPU registration mismatch")
    prefix=folder/"native"
    arm=report[name.split("-")[1]]
    batches={"profile-0":[]}
    captures={}
    for role,end in (("reference",16667),("device",70000)):
        stem=f"tidy3d-mirror-y-20nm-{role}-run-gpu"
        p=prefix/(stem+".json")
        data=json.loads(p.read_bytes())
        clk=arm["clock"][role]
        windows=data["performance"]["measured_windows"]
        require(sha(p)==clk["receipt_sha256"] and sha(p.with_suffix(".npz"))==clk["raw_sha256"]
                and data["executed_steps"]==end and windows[0]["start"]==0 and windows[-1]["end"]==end
                and data["actual_execution_device"]=="cuda:0","Role identity mismatch")
        captures[role]=clk["acquisition_id"]
        parts=["reference-3"] if role=="reference" else ["device-19"]
        offset=0
        for batch in parts:
            count=int(batch.split("-")[1])
            group=windows[offset:offset+count]
            require(len(group)==count,"Missing windows")
            u,v=group[0]["start"],group[-1]["end"]
            process=json.loads((folder/f"{role}-{u}-{v}-process.json").read_bytes())
            resource=prefix/f"{stem}-resource-{u}-{v}.json"
            require(process["start"]==u and process["end"]==v and process["resources_sha256"]==sha(resource)
                    and process["driver_sha256"]==sha(DIR/"batch_metric_lead.py"),"Changed interval")
            expected=control.clock(folder,role,data,horizons=job.fixed.END_FS,protocol=job.fixed.PROTOCOL)
            expected["windows"]=[dict(start=w["start"],end=w["end"],sha=w["sha256"],
                **{k:w["performance"][k] for k in ("acquisition_id","synchronized_step_seconds",
                    "cuda_event_elapsed_seconds","compile_seconds")}) for w in windows]
            log=(logs/f"{name}-gpu-{tag}-{batch}.log").read_text()
            reconcile(clk,expected,process["wall_seconds"],log,name,role)
            batches[batch]=[(row,end) for row in group]
            offset+=count
        require(len(windows)==offset and clk["wall_since_step"]==0,"Unexpected restart")
    batches["reduce-1"]=[]
    checks={key:monitor(logs,tag,name,host,key,records,False) for key,records in batches.items()}
    require(not any(c["failures"] for c in checks.values()),"Failed allocation")
    return dict(captures=captures,processes=checks,allocation_clean=True)


def difference(a,b):
    """Diagnostics only. Even a one-bit difference still fails exact repeatability."""
    if a.dtype!=b.dtype or a.shape!=b.shape:
        return dict(incompatible=True)
    changed=0
    n=0
    peak=largest=0.
    for pos in range(0,a.size,65536):
        x,y=(v.flat[pos:pos+65536] for v in (a,b))
        require(np.isfinite(x).all() and np.isfinite(y).all(),"Nonfinite diagnostic")
        changed+=int(np.any(x.view(np.uint8).reshape(len(x),-1)!=y.view(np.uint8).reshape(len(y),-1),axis=1).sum())
        n+=int(np.count_nonzero(x!=y))
        dt=np.result_type(x.dtype,np.float64)
        peak=max(peak,float(np.max(abs(x.astype(dt)))))
        largest=max(largest,float(np.max(abs(x.astype(dt)-y.astype(dt)))))
    return dict(elements=a.size,changed_bits_in_elements=changed,unequal_values=n,
                peak_abs_first=peak,max_abs_change=largest)


def identical(first,second):
    with np.load(first,allow_pickle=False) as a,np.load(second,allow_pickle=False) as b:
        require(len(a.files)==len(b.files)==len(set(a.files)) and set(a.files)==set(b.files),"Different exports")
        rows={}
        for k in a.files:
            x,y=a[k],b[k]
            equal=x.shape==y.shape and x.dtype==y.dtype and np.array_equal(x,y)
            def identity(arr):
                return [arr.dtype.str,list(arr.shape),hashlib.sha256(np.ascontiguousarray(arr)).hexdigest()]
            old,new=identity(x),identity(y)
            rows[k]=dict(first=old,same=bool(equal and old==new))
            if not rows[k]["same"]:
                rows[k]["repeat"]=new
                rows[k]["difference"]=difference(x,y)
        return rows


INVENTORY="128bf27237da5a20f30fb6e4747403b99111bbadf318bc1d2a46879f35db1f26"
RESUME="d0219e3ddce4c1d276f1d656e25f9eae65ad1fb75dc758bfa2d2a95f7902b1b1"


def interrupted(root,logs):
    # There is deliberately no call to the optical reducer for this incomplete trial.
    base=root/"span01-restore"
    inventory=logs/"span01-restore-inventory.json"
    require(sha(inventory)==INVENTORY,"Changed recovery inventory")
    files=json.loads(inventory.read_bytes())
    require(len(files)==69 and {str(p.relative_to(base)) for p in base.rglob("*") if p.is_file()}==set(files),
            "Incomplete recovered trial")
    for name,expected in files.items():
        p=base/name
        require(p.resolve()==p.absolute() and sha(p)==expected,"Changed diagnostic file")
    native=base/"span-fixed/native"
    stem="tidy3d-mirror-y-20nm-"
    saved=native/(stem+"device-run-gpu-resume")
    path=saved/"resume.json"
    require(sha(path)==RESUME,"Different interrupted manifest")
    data=json.loads(path.read_bytes())
    require(data["end"]==36667 and len(data["windows"])==9
            and sha(saved/data["state_file"])==data["state_sha256"],"Different last saved state")
    prefix="span-fixed-gpu-b-late-6."
    log=logs/(prefix+"log")
    failure=[line for line in log.read_text().splitlines() if FAIL.search(line)]
    require(any("CUDA_ERROR_OUT_OF_MEMORY" in line for line in failure) and
            (logs/(prefix+"time")).stat().st_size==0,"Missing interruption record")
    n=0
    for w in data["windows"]:
        require(w["start"]==n and sha(saved/w["file"])==w["sha256"] and
                w["performance"]["device"]=="cuda:0","Broken diagnostic window")
        n=w["end"]
    require(n==data["end"],"No matching interrupted end")
    # Verify timing only through the last closed process.
    host=sha(base/"span-fixed.json")
    reference=json.loads((native/(stem+"reference-run-gpu.json")).read_bytes())
    prior={"profile-0":[],"reference-3":[(row,16667) for row in reference["performance"]["measured_windows"]],
           "early-6":[(row,70000) for row in data["windows"][:6]]}
    checked={k:monitor(logs,"b","span-fixed",host,k,v,False) for k,v in prior.items()}
    return data,dict(inventory=INVENTORY,resume=RESUME,processes=checked,failures=failure,
                    partial_log=sha(log),allocation_clean=False,closed_end=26667,saved_end=n)


def compare_partial(root,data,clean):
    def folder(name):
        return root/name/"span-fixed/native"
    prev,live=map(folder,("span01-restore","span01-native"))
    ref="tidy3d-mirror-y-20nm-reference-run-gpu.npz"
    device="tidy3d-mirror-y-20nm-device-run-gpu"
    fields=identical(prev/ref,live/ref)
    require(sha(prev.parent.parent/"span-fixed.json")==clean["host"]["span-fixed"],"Different host plans")
    meta=json.loads((live/(device+".json")).read_bytes())
    require(all(data["binding"][k]==meta[k] for k in (
        "epsilon_sha256","source_eh_sha256","source_delay_sha256","grid_implementation_sha256",
        "worker_sha256","dt_seconds","physical_study","study_implementation_sha256")),"Different worker inputs")
    steps=meta["performance"]["measured_windows"]
    saved=prev/(device+"-resume")
    result={}
    differences={}
    with np.load(live/(device+".npz"),allow_pickle=False) as output:
        for k in ("upper","output","energy_history"):
            arr=output[k]
            require(len(arr)==19,"Wrong final length")
            for i,w in enumerate(data["windows"]):
                require(w["end"]==steps[i]["end"] and
                        w["performance"]["acquisition_id"]!=steps[i]["performance"]["acquisition_id"],
                        "Different or reused interval")
                with np.load(saved/w["file"],allow_pickle=False) as raw:
                    require(set(raw.files)=={"upper","output","energy_history"},"Incomplete diagnostic export")
                    a,b=raw[k],arr[i]
                    same=(a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes())
                    result.setdefault(str(w["end"]),{})[k]=same
                    if not same:
                        differences.setdefault(str(w["end"]),{})[k]=difference(a,b)
            del arr
    return dict(reference=fields,windows=result,differences=differences,
                all_available_bytes_equal=all(row["same"] for row in fields.values())
                    and all(all(r.values()) for r in result.values()))


def review(root,logs,clean,fixed_only):
    require(sha(DIR.parent/"docs/verification/span01-restart.md")==PLAN,"Changed protocol")
    new=json.loads(gzip.decompress(clean.read_bytes()))
    require(new["code"]==sha(DIR/"review_span01.py"),"Different reduction")
    repeat=root/"span01-native"
    data,failed=interrupted(root,logs)
    history=dict(fixed=acquisition(repeat,logs,"span-fixed","c",new))
    if not fixed_only:
        history["wide"]=acquisition(repeat,logs,"span-wide","c",new)
    ids=[uid for row in history.values() for uid in row["captures"].values()]
    require(len(set(ids))==len(ids) and all(ids),"Repeated acquisition ID")
    return dict(primary=sha(clean),code=sha(__file__),plan=PLAN,histories=history,
                interrupted=failed,comparison=compare_partial(root,data,new))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","logs","clean","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--fixed-only",action="store_true")
    a=p.parse_args()
    report=review(a.root,a.logs,a.clean,a.fixed_only)
    with a.output.open("xb") as stream:
        stream.write(gzip.compress(json.dumps(report,sort_keys=True,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    print("Interrupted trial compared with clean repeat",report["comparison"]["all_available_bytes_equal"])
