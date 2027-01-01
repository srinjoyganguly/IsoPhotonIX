"""Check installed interval and whole-profile exports against the raw signed fields."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import re

import numpy as np

from backend.guide_mesh import mesh_comparison
from scripts import review_fine_guide as native
from scripts.review_dense_studio import memory, read, require, sha
from scripts.review_studio52 import BASE, capacity, configuration

BROWSER = Path("frontend/browser-guide-mesh.cjs")
NOW = 18/.299792458


def reference(r):
    path = native.BASE if r == 40 else BASE
    require(sha(path) == {40:"95b0a0e94792a51ac184518ee4ac7dd2f2b5ed8cb35117dd48db7cb738468f11",
        52:"e49ae2547590fbf946eee8cbcd2ed6afde927943d8ea72ca84073d8379b58d47"}[r], "Control identity")
    record = json.loads(gzip.decompress(path.read_bytes()))
    return record["cases"][-1]["record"] if r == 40 else record["cpu"]


def volume(path, r, gpu):
    # XYZ doubles in the independent control. Studio stores ZYX floats.
    raw = native.d.HOME/f"fine{r}-cpu"
    if gpu:
        require(native.d.inspect(raw,r) == reference(r)["arrays"], "Changed native CPU fields")
    with np.load(path/"arrays.npz",allow_pickle=False) as data:
        field = data["fields"]
        axes = [data[k+"_um"] for k in "xyz"]
        require(field.dtype==np.float32 and field.shape==(3,4*r,4*r,8*r)
                and np.array_equal(data["field"],field[1]), "Wrong primary field")
        if gpu:
            for name, sample in zip(("Ex","Ey","Ez","Dielectric","x","y","z"),
                                    (*field,data["epsilon"],*axes),strict=True):
                control = np.load(raw/(name+".npy"),mmap_mode="r",allow_pickle=False)
                expected = control.T.astype(np.float32) if control.ndim==3 else control
                require(expected.dtype==sample.dtype and expected.shape==sample.shape and
                        np.array_equal(sample.view("u"+str(sample.itemsize)),expected.view("u"+str(sample.itemsize))),
                        "Different converted "+name)
        return native.rows(axes,field[1].T.astype(float))


def interval(c, f, a, b):
    require(len(c)==len(f)==101 and 0<=min(a,b)<max(a,b)<101 and np.isfinite([c,f]).all(),
            "Bad marked range")
    lo,hi=sorted([a,b])
    span=slice(lo,hi+1)
    diff=np.subtract(f,c)
    selected=diff[span]
    l2=math.hypot(*selected)
    ref=math.hypot(*f[span])
    total=math.hypot(*diff)
    return dict(A=a,B=b,count=len(selected),maximum=lo+int(np.argmax(abs(selected))),
                rms=l2/math.sqrt(len(selected)),relative_l2=l2/ref if ref else None,
                share_squared=(l2/total)**2 if total else None)


def verify_csv(path, x, y, grids, clock, coarse, fine, marks=None):
    fields="x_um,y_um,z_um,coarse_cells_per_um,fine_cells_per_um,"
    ey="coarse_Ey_au,fine_Ey_au,fine_minus_coarse_au"
    expected=(("sample,marker,"+fields+"actual_fs,") if marks else fields)+ey
    with path.open(newline="") as stream:
        header,*rows=csv.reader(stream)
    require(header==expected.split(","), "Unexpected columns")
    indices=range(min(marks),max(marks)+1) if marks else range(101)
    for i,row in zip(indices,rows,strict=True):
        if marks:
            require(row[:2]==[str(i),dict(zip(marks,"AB",strict=True)).get(i,"")], "Endpoint label")
            row=row[2:]
        u,v=coarse[i],fine[i]
        require(list(map(float,row))==[x[i],y[i],0,*grids,*([clock] if marks else []),u,v,v-u],
                "Wrong sample or signed value")
    return sha(path)


def audit(home,gpu):
    grids=(40,52) if gpu else (16,20)
    target="gpu" if gpu else "cpu"
    source,=home.glob("guide-*.json")
    report=read(source)
    roles=("coarse","fine")
    ids=[report[k]["id"] for k in roles]
    require(len(set(ids))==2 and all(re.fullmatch("[a-f0-9]{32}",i) for i in ids)
            and source.stem=="guide-"+"-".join(ids), "Unexpected pair")
    runs=home/"state/runs"
    require({p.parent.name for p in runs.glob("*/job.json")}==set(ids), "Extra or missing job")
    jobs=[read(runs/i/"job.json") for i in ids]
    require([j["id"] for j in jobs]==ids and report==mesh_comparison(*jobs,runs), "Changed report")
    log=(home/"trial.log").read_text()
    require("Verified four profiles, CSV, JSON, controls and response rejection" in log, "Browser incomplete")
    receipts=[]
    profiles=[]
    for i,r,job,role in zip(ids,grids,jobs,roles,strict=True):
        cfg,meta=job["config"],job["result"]
        row=report[role]
        perf=meta["performance"]
        hwm=job["host_memory_observation"]["max_observed_kernel_hwm_kib"]
        require(cfg["device"]==target and row["resolution"]==r and row["steps"]==36*r
                and math.isclose(row["actual_fs"],NOW,rel_tol=1e-13)
                and row["requested_fs"]==(NOW if r==52 else 60) and perf["acquisition_id"]
                and 0<job["elapsed_s"]<300 and 0<hwm<4096*1024 and
                f"completed {i} {target} {r} " in log, "Wrong trial, clock or memory")
        if gpu:
            b=meta["meep_backend"]
            native.gpu_clock(dict(timing=perf,backend=b,wall_s=job["elapsed_s"]),r)
            require(b["name"]=="cuda" and b["backend_steps"]==36*r and b["fallback_steps"]==0 and
                    b["uploads"]==b["downloads"]==1 and b["allow_cpu_fallback"] is False,"CUDA execution")
            if r==52:
                require(cfg==configuration(),"Changed preset")
                capacity(cfg,meta["free_mib"])
        profiles.append(volume(runs/i,r,gpu))
        receipts.append(dict(**{k:v for k,v in row.items() if k!="ey"},job=sha(runs/i/"job.json"),
                             acquisition=perf["acquisition_id"],elapsed_s=job["elapsed_s"],peak_kib=hwm))
    require(len({v["acquisition"] for v in receipts})==2,"Repeated acquisition")
    values={}
    exports={source.name:sha(source)}
    previous=json.loads(gzip.decompress(BASE.read_bytes()))["mesh"]["40"] if gpu else {}
    for k,line in zip(["axis","1.0","1.5","2.0"],[report,*report["transverse"]["profiles"]],strict=True):
        along=k=="axis"
        x=report["x_um"] if along else [float(k)]*101
        y=[0]*101 if along else report["transverse"]["y_um"]
        u,v=[report[key]["ey"] if along else line[key] for key in roles]
        for actual,control in zip((u,v),profiles,strict=True):
            np.testing.assert_allclose(actual,control[k],rtol=1e-12,atol=1e-14)
        metrics=native.relative(*[p[k] for p in profiles])
        for tag,key in (("trace","relative_l2"),("mean_square","relative_mean_square")):
            require(abs(line["metrics"][key]-metrics[tag])<1e-12,"Whole line readout")
        if gpu:
            # Report the measured change from the original double-precision lines.
            # Apply the original 5% limit directly to the saved float32 fields.
            require(previous[k]["passed"] and metrics["passed"],"GPU mesh agreement")
            metrics["change_after_conversion"]={t:metrics[t]-previous[k][t] for t in ("trace","mean_square")}
        suffix="" if along else f"-x{float(k):g}um"
        marks={"axis":(100,0),"2.0":(72,27)}.get(k)
        for selected in ([None,marks] if marks else [None]):
            s=suffix if not selected else ("-x-0-A100-B0" if along else "-y-2-A72-B27")
            p=source.with_name(source.stem+s+".csv")
            exports[p.name]=verify_csv(p,x,y,grids,report["fine"]["actual_fs"],u,v,selected)
        if marks:
            metrics["interval"]=interval(u,v,*marks)
        values[k]=metrics
    result=dict(target=target,versions=report["physical_inputs"]["versions"],runs=receipts,
                profiles=values,exports=exports,build=sha(home/"build.json"),log=sha(home/"trial.log"))
    if gpu:
        result["resources"]=memory(home)
        require(result["resources"]["browser_sha256"]==sha(BROWSER),"Changed browser")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("cpu","gpu","output"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    cpu,gpu=audit(args.cpu,False),audit(args.gpu,True)
    require(cpu["build"]==gpu["build"],"Different packages")
    report=dict(cpu=cpu,gpu=gpu,script=sha(Path(__file__)),browser=sha(BROWSER),artifacts=read(args.gpu/"build.json")["artifacts"])
    with args.output.open("xb") as out:
        out.write(gzip.compress(json.dumps(report,allow_nan=False,sort_keys=True,separators=(",",":")).encode(),mtime=0))
    print(cpu["profiles"],gpu["profiles"])
