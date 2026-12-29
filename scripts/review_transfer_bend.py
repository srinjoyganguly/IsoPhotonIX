"""All strings use frequency-major order and p/f/i. Phase rows use cross, bar, sum, bar-cross."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts import transfer_bend as w
from scripts.review_bend_xy import compare,digest,encoded,project,values


def settled(d,m):
    end=d["elapsed_fs"]*.299792458
    h=d["history"]
    return (d["settled"] and abs(d["source_end_fs"]*.299792458-75)<1e-9
        and abs(end-d["steps"]/(2*m))<1e-9 and 107<=end<=375+.5/m
        and len(h)>=2 and h[-1][0]-h[-2][0]==8 and end-h[-1][0]<=.5/m+1e-9
        and all(75<t<=end+1e-9 and 0<=e<=1e-4 and 0<=a<=.002 for t,e,a in h[-2:]))


def score(root,m):
    cfg,_=w.inputs(m)
    base=w.PLAN.parent
    path=root/str(m)/"run.json"
    run=json.loads(path.read_bytes())
    if (run["plan"]!=digest(w.PLAN) or run["script"]!=digest(Path(w.__file__))
            or run["raw"]!=digest(path.with_name("fields.npz"))):
        raise ValueError("Stale transfer")
    d=run["device"]
    old=json.load(gzip.open(base/"circuit-bend-xy.json.gz"))
    pair=[old["null"],old["cut"]] if m==16 else json.load(gzip.open(w.RESULT))["runs"][:2]
    null,cut=values([r["s"] for r in pair])
    s=values(run["s"])
    data=json.loads((base/"hierarchy-straight-referenced.json").read_bytes())
    ok=settled(d,m)
    for r,k in zip(pair,("null","cut")):
        p=Path("datasets")/("circuit-junction-length/"+k if m==16 else "circuit-bend-r20/1-"+k)/"run.json"
        a=json.loads(p.read_bytes())
        if (digest(p)!=r["receipt"] or a["material"]["original"]!=run["original"] or not settled(a["device"],m)
                or a["s"]!=r["s"] or digest(p.with_name("fields.npz"))!=a["raw"]):
            raise ValueError(p)
    def gates(x,y):
        return "".join(compare(a,b if ok else None)["status"][0] for a,b in zip(x.flat,y.flat,strict=True))
    phase=raw=excess=""
    for i,f in enumerate(cfg["model"]["frequency_per_um"]):
        ref,=[r for r in data["straight_references"] if r["mesh"]==m and
              r["launch"]=="left_upper" and r["wavelength_um"]==1/f]
        rows={r["outgoing"]:r for r in data["ports"] if r["incoming"]=="left_upper" and r["wavelength_um"]==1/f}
        if not ref["reference_pass"] or not all(r["comparisons"][f"cross_engine_{m}"]["eligible"] for r in rows.values()):
            raise ValueError("Invalid archived phase")
        y=np.array([complex(*rows[k]["amplitudes"][f"fdtdx{m}"]["signed_device"]) for k in ("right_lower","right_upper")])
        raw+=gates(s[i,2:],y)
        h=complex(*ref["meep_H"])/complex(*ref["fdtdx_H"])
        y=y*(h/abs(h))
        excess+=gates(s[i,2:],y)
        for x,a,b in zip(project(s[i]),project(null[i]),project([0,0,*y])):
            phase+=("p" if np.angle(x/a)<0 and abs(np.angle(x/b))<=.12 else "f") if (
                ok and min(abs(z)**2 for z in (x,a,b))>.02) else "i"
    return dict(s=run["s"],receipt=digest(path),steps=d["steps"],seconds=run["seconds"],KiB=run["KiB"],
                settled=ok,phase=phase,raw=raw,excess=excess,null=gates(s,null),cut=gates(s,cut))


if __name__=="__main__":
    data={str(m):score(Path(sys.argv[1]),m) for m in (16,20)}
    data.update(plan=digest(w.PLAN),review=digest(Path(__file__)))
    with Path(sys.argv[2]).open("xb") as f:
        f.write(encoded(data))
