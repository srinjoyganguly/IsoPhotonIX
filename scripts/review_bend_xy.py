"""Determine whether the missing in-plane cross terms suffice for the phase change."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts import measure_bend_xy as worker
from scripts.measure_short_coupler import digest, native
from scripts.predict_short_coupler import encoded
from scripts.review_short_coupler import compare, values


def project(v):
    c,b=v[2:]
    return np.asarray([c,b,b+c,b-c])


def column(root,role):
    f=root/role/"run.json"
    row=json.loads(f.read_bytes())
    if (digest(f)!=f.with_suffix(".sha256").read_text() or row["plan"]!=digest(worker.PLAN)
            or row["raw"]!=digest(f.with_name("fields.npz")) or row["role"]!=role
            or row["worker"]!=digest(Path(worker.__file__)) or len(row["cpu"])!=1):
        raise ValueError("Changed run")
    d=row["device"]
    start=d["source_end_fs"]*native.C_UM_PER_FS
    end=d["elapsed_fs"]*native.C_UM_PER_FS
    row["qualified"]=bool(d["settled"] and start+32<=end<=start+300+.032 and len(d["history"])>=2
        and all(t>start and 0<=e<=.0001 and 0<=z<=.002 for t,e,z in d["history"][-2:]))
    d["history"]=d["history"][-2:]
    row["receipt"]=digest(f)
    return row


def analysis(root):
    model=worker.control()["model"]
    old=values(json.loads((worker.ROOT/"report.json").read_bytes())["s"])[:,:,1]
    archive=json.loads(worker.PLAN.with_name("hierarchy-straight-referenced.json").read_bytes())
    null,cut=[column(root,x) for x in ("null","cut")]
    a,b=null["material"],cut["material"]
    if (a["original"]!=b["original"] or a["original"]!=a["active"] or b["active"]==a["active"]
            or a["nonzero"]!=b["nonzero"] or a["before"]!=b["before"] or a["before"]!=a["after"]
            or np.max(b["after"])!=0):
        raise ValueError("Invalid intervention")
    x,y=values(null["s"]),values(cut["s"])
    repeat=np.max(abs(old-x))
    valid=repeat<=1e-6 and null["qualified"] and cut["qualified"]
    changes=[]
    for i,f in enumerate(model["frequency_per_um"]):
        wave=1/f
        ref,=[r for r in archive["straight_references"] if
              (r["launch"],r["mesh"],r["wavelength_um"])==("left_upper",16,wave)]
        ports={p["outgoing"]:p for p in archive["ports"] if
               (p["incoming"],p["wavelength_um"])==("left_upper",wave)}
        ok=valid and ref["reference_pass"] and all(v["comparisons"]["cross_engine_16"]["eligible"] for v in ports.values())
        paired=[project(x[i]),project(y[i])]
        for engine in ("meep","fdtdx"):
            v=[complex(*ports[label]["amplitudes"][engine+"16"]["signed_device"])
               for label in ("right_lower","right_upper")]
            if engine=="meep":
                np.testing.assert_allclose(old[i,2:],v,rtol=0,atol=1e-8)
            paired.append(project([0,0,*v])/complex(*ref[engine+"_H"]))
        for u,v,m,g in zip(*paired,strict=True):
            result={"status":"inconclusive"}
            if ok and min(abs(z)**2 for z in (u,v,m,g))>.02:
                target=np.angle(g/m)
                shift=np.angle(v/u)
                residual=np.angle((v/u)/(g/m))
                result=dict(target=target,shift=shift,error=residual,status="pass" if abs(residual)<=.12 else "fail")
            changes.append(result)
    both=[compare(z,w if valid else None) for z,w in zip(y.flat,x.flat,strict=True)]
    return dict(order="Frequency then S12,S22,S32,S42. Phase shift rows S32,S42,sum,bar minus cross.",
                null=null,cut=cut,maximum_null_error=repeat,original=native.as_pairs(old),paired=both,phase=changes,
                review=digest(Path(__file__)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    data=analysis(a.root)
    with a.output.open("xb") as dest:
        dest.write(encoded(data))
    print(data["maximum_null_error"])
    for key in ("paired","phase"):
        print(key,[r["status"] for r in data[key]])
