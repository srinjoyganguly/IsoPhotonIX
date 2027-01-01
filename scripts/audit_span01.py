"""Reconcile both allocation histories with the native beam study. Run after review_span01."""
import argparse
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np

PLAN="b2d57b744f880a7f2efea5fc2405c88f7c2c76fe21643c154c824a82fcb80d43"
DIR=Path(__file__).resolve().parent
FAIL=re.compile(r"failed to allocate|out[ _]of[ _]memory|resource_exhausted|CUDA_ERROR|"
                r"allocation failed|\bOOM\b|Traceback \(most recent call last\)",re.I)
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


def acquisition(path,logs,name,tag,report,diagnostic=False):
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
        parts=(["reference-3"] if role=="reference" else
               ["early-6","late-6","finish-7"] if diagnostic else ["device-19"])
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
            batches[batch]=[(row,end) for row in group]
            offset+=count
        require(len(windows)==offset and (diagnostic or clk["wall_since_step"]==0),"Unexpected restart")
    batches["reduce-1"]=[]
    checks={key:monitor(logs,tag,name,host,key,records,diagnostic) for key,records in batches.items()}
    require(any(c["failures"] for c in checks.values())==diagnostic,"Lost the failed allocation")
    return dict(captures=captures,processes=checks,allocation_clean=not diagnostic)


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
        return rows


def review(root,logs,trial,clean,fixed_only):
    require(sha(DIR.parent/"docs/verification/span01-restart.md")==PLAN,"Changed protocol")
    old,new=[json.loads(gzip.decompress(p.read_bytes())) for p in (trial,clean)]
    require(old["code"]==new["code"]==sha(DIR/"review_span01.py") and old["host"]==new["host"],
            "Different reduction")
    diagnostic=root/"span01-restore"
    repeat=root/"span01-native"
    history=dict(first=acquisition(diagnostic,logs,"span-fixed","b",old,True),
                 fixed=acquisition(repeat,logs,"span-fixed","c",new))
    if not fixed_only:
        history["wide"]=acquisition(repeat,logs,"span-wide","c",new)
    ids=[uid for row in history.values() for uid in row["captures"].values()]
    require(len(set(ids))==len(ids) and all(ids),"Repeated acquisition ID")
    arrays={}
    for role in ("reference","device"):
        stem=Path("span-fixed/native")/f"tidy3d-mirror-y-20nm-{role}-run-gpu.npz"
        arrays[role]=identical(diagnostic/stem,repeat/stem)
    matches=all(v["same"] for fields in arrays.values() for v in fields.values())
    return dict(archive=sha(trial),primary=sha(clean),code=sha(__file__),plan=PLAN,histories=history,
                arrays=arrays,byte_identical=matches)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","logs","trial","clean","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--fixed-only",action="store_true")
    a=p.parse_args()
    report=review(a.root,a.logs,a.trial,a.clean,a.fixed_only)
    with a.output.open("xb") as stream:
        stream.write(gzip.compress(json.dumps(report,sort_keys=True,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    print("Diagnostic compared with clean repeat",report["byte_identical"])
