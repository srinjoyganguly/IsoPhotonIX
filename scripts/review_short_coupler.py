"""Score the held-out direct output column, unchanged control and mesh test separately."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.measure_short_coupler import checked, digest, native
from scripts.predict_short_coupler import baseline, encoded, forecast
from scripts.project_short_coupler import PREDICTION


def values(pairs):
    x=np.asarray(pairs)
    if x.shape[-1]!=2 or not np.isfinite(x).all():
        raise ValueError("Expected finite signed pairs")
    return x[...,0]+1j*x[...,1]


def compare(x,y):
    if x is None or y is None:
        return {"status":"inconclusive"}
    px,py=abs(x)**2,abs(y)**2
    delta=abs(x-y)
    strong=min(px,py)>.02
    phase=np.angle(x*y.conjugate()) if strong else None
    ok=abs(px-py)<=.035 and delta<=.06 and (abs(phase)<=.12 if strong else delta<=.04)
    return dict(power=px-py,complex=delta,phase=phase,status="pass" if ok else "fail")


def modal(old,new,channel):
    rows=[]
    for s,fit in zip((1,-1),channel["parities"]):
        a=old[2]+s*old[3]
        b=new[2]+s*new[3]
        if not channel["eligible"] or min(abs(a)**2,abs(b)**2)<=.02:
            rows.append(dict(sign=s,status="inconclusive"))
            continue
        actual=np.angle(b*a.conjugate())
        expected=2*np.pi*1.5*(channel["straight"]-fit["index"])/channel["wavelength_um"]
        error=np.angle(np.exp(1j*(expected-actual)))
        rows.append(dict(sign=s,actual=actual,expected=expected,error=error,
                         status="pass" if abs(error)<=.12 else "fail"))
    return rows


def settled(device):
    end=device["source_end_fs"]*native.C_UM_PER_FS
    elapsed=device["elapsed_fs"]*native.C_UM_PER_FS
    return (device["settled"] and end+32-1e-10<=elapsed<=end+140+.04 and len(device["history"])>=2
            and all(end<t<=elapsed+1e-10 and 0<=e<=1e-4 and 0<=d<=.002
                    for t,e,d in device["history"][-2:]))


def collect(root,m,prediction):
    folder=root/f"r{m}"
    run=checked(folder,m)
    path=folder/"projection.json"
    p=json.loads(path.read_bytes())
    versions={digest(Path(__file__).with_name("project_short_coupler.py"))}
    if prediction==PREDICTION:
        versions.add("c33e334a9631850802d8b85aa9a4ad1d996643d081030f4ab890846082a85ef6")
    if (p["raw"]!=run["raw"] or p["mesh"]!=m or p["forecast"]!=digest(prediction)
            or p["projector"] not in versions
            or digest(path)!=path.with_suffix(".sha256").read_text()):
        raise ValueError("Projection lineage mismatch")
    old=baseline(m)
    current=values(p["measured"])
    if current.shape!=old.shape or not np.all(np.asarray(p["incident_flux"])>0):
        raise ValueError("Invalid signed column or incident flux")
    change=np.max(abs(values(p["repeat"])-old))
    if change!=p["projection_max_change"] or max(change,p["incident_change"])>1e-8:
        raise ValueError("Baseline MPB replay changed")
    meta={k:run[k] for k in ("raw","reference","seconds","peak_KiB","worker","device","affinity")}
    meta.update(projection={k:v for k,v in p.items() if k!="repeat"},checkpoint=digest(folder/"fields.json"),
                baseline=native.as_pairs(old),projection_sha256=digest(path),
                guided_power=np.sum(abs(current)**2,axis=1).tolist())
    return meta,old,current


def report(root,prediction=PREDICTION):
    frozen=gzip.decompress(prediction.read_bytes())
    if gzip.decompress(encoded(forecast(root)))!=frozen:
        raise ValueError("Frozen prediction mismatch")
    models=json.loads(frozen)["models"]
    records,tests={},dict(prediction=[],unchanged=[],mesh20_minus_16=[],parity=[])
    prior=None
    for m in (16,20):
        record,old,direct=collect(root,m,prediction)
        records[m]=record
        ok=settled(record["device"])
        for j,c in enumerate(models[str(m)]["channels"]):
            predicted=values(c["predicted"]) if c["eligible"] else [None]*4
            for k in range(4):
                y=direct[j,k] if ok else None
                tests["prediction"].append(compare(predicted[k],y))
                tests["unchanged"].append(compare(old[j,k],y))
                if m==20:
                    tests["mesh20_minus_16"].append(compare(y,prior[j,k] if prior is not None else None))
            tests["parity"].extend(modal(old[j],direct[j],c) if ok
                                   else [dict(sign=s,status="inconclusive") for s in (1,-1)])
        if m==16 and ok:
            prior=direct
    summary={name:{key:sum(t["status"]==key for t in rows) for key in ("pass","fail","inconclusive")}
             for name,rows in tests.items()}
    return dict(order="16 then 20, native frequency, S11/S21/S31/S41 or +/-. Errors first minus direct.",
                forecast=digest(prediction),review=digest(Path(__file__)),runs=records,tests=tests,counts=summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--prediction",type=Path,default=PREDICTION)
    args=p.parse_args()
    result=report(args.root,args.prediction)
    with args.output.open("xb") as dest:
        dest.write(encoded(result))
    print(result["counts"])
