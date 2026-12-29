"""Score independent r20 upper launches before testing longitudinal symmetry."""
import argparse
import json
from pathlib import Path
import numpy as np

from scripts import measure_bend_r20 as worker
from scripts.review_bend_xy import compare,digest,encoded,project,values


def read(root,i,role):
    folder=root/f"{i}-{role}"
    p=folder/"run.json"
    v=json.loads(p.read_bytes())
    if (v["role"]!=role or v["input"]!=i or v["worker"]!=digest(Path(worker.__file__))
        or v["plan"]!=digest(worker.PLAN) or v["raw"]!=digest(folder/"fields.npz")
        or digest(p)!=p.with_suffix(".sha256").read_text() or len(v["cpu"])!=1):
        raise ValueError(folder)
    d=v["device"]
    start=d["source_end_fs"]*.299792458
    end=d["elapsed_fs"]*.299792458
    ok=(d["settled"] and start+32<=end<=start+300.026 and len(d["history"])>=2
        and all(t>start and e<=.0001 and z<=.002 for t,e,z in d["history"][-2:]))
    return dict(s=v["s"],receipt=digest(p),settled=ok,steps=d["steps"],
                seconds=v["seconds"],KiB=v["peak_KiB"],cpu=v["cpu"]),v["material"]


def review(root):
    runs,mats=[],[]
    prior=values(json.loads((worker.ROOT/"report.json").read_bytes())["s"])
    for i in [1,3]:
        cfg,_=worker.inputs(i)
        for role in ["null","cut"]:
            r,m=read(root,i,role)
            runs.append(r)
            mats.append(m)
    a,b,c,d=mats
    if (a!=c or b!=d or a["original"]!=a["active"] or a["original"]!=b["original"]
        or a["active"]==b["active"] or a["before"]!=a["after"] or a["before"]!=b["before"]
        or a["nonzero"]!=b["nonzero"] or np.max(b["after"])!=0):
        raise ValueError("Unmatched physical intervention")
    x,y,u,v=values([r["s"] for r in runs])
    repeat=[np.max(abs(x-prior[:,:,1])),np.max(abs(u-prior[:,:,3]))]
    ok=all(r["settled"] for r in runs) and max(repeat)<=1e-6
    swap=lambda z:z[:,[2,3,0,1]]
    def gates(t,w):
        return "".join(compare(p,q if ok else None)["status"][0] for p,q in zip(t.flat,w.flat,strict=True))
    rows=[]
    data=json.loads(worker.PLAN.with_name("hierarchy-straight-referenced.json").read_bytes())
    for ref in data["straight_references"]:
        if ref["mesh"]!=20:
            continue
        name=ref["launch"]
        i=cfg["input_ports"].index(name)
        wave=ref["wavelength_um"]
        k,=[j for j,f in enumerate(cfg["model"]["frequency_per_um"]) if 1/f==wave]
        ports={p["outgoing"].split("_")[1]:p for p in data["ports"] if
               p["incoming"]==name and p["wavelength_um"]==wave}
        valid=ok and ref["reference_pass"] and all(p["comparisons"]["cross_engine_20"]["eligible"] for p in ports.values())
        pair=[project(z[k]) for z in ((x,y) if i==1 else (swap(u),swap(v)))]
        for engine in ("meep","fdtdx"):
            t=[complex(*ports[z]["amplitudes"][engine+"20"]["signed_device"]) for z in ("lower","upper")]
            if engine=="meep":
                np.testing.assert_allclose(t,prior[k,[2,3] if i==1 else [0,1],i],atol=1e-8,rtol=0)
            pair.append(project([0,0,*t])/complex(*ref[engine+"_H"]))
        for n,g,h,f in zip(*pair,strict=True):
            residual=np.angle(g*h/(n*f))
            shift=np.angle(g/n)
            rows.append([i,k,shift,residual,bool(shift<0 and abs(residual)<=.12)
                         if valid and min(abs(r)**2 for r in (n,g,h,f))>.02 else None])
    if len(rows)!=24:
        raise ValueError("Lost a wavelength or direction")
    return dict(review=digest(Path(__file__)),plan=digest(worker.PLAN),runs=runs,null_error=repeat,
        order="left null,cut then right null,cut. Phase input index, bin, shift, residual rad, pass. Lower, upper, sum, upper-lower.",
        phase=rows,paired=[gates(y,x),gates(v,u)],mirror=[gates(swap(u),x),gates(swap(v),y)])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    data=review(a.root)
    with a.output.open("xb") as f:
        f.write(encoded(data))
    print(data["paired"],data["mirror"],[r[-1] for r in data["phase"]])
