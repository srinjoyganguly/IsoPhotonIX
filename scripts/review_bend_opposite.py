"""Frequency-major right-upper tests. Signed phase rows use cross, bar, sum, bar-cross."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scripts import measure_bend_opposite as w
from scripts.review_bend_xy import compare, digest, encoded, project, values
from scripts.review_transfer_bend import settled

DOC=w.PLAN.parent


def packet(key):
    return json.loads(gzip.decompress((DOC/(key+".json.gz")).read_bytes()))


def gates(x,y,valid):
    return "".join(compare(a,b if valid else None)["status"][0] for a,b in zip(x.flat,y.flat,strict=True))


def column(s):
    x=values(s)
    if x.shape!=(3,4):
        raise ValueError(x.shape)
    return x


def run(root,m,cut):
    model,ref,null,source,material=w.inputs(m,cut)
    folder=root/("cut" if cut else str(m))
    p=folder/"run.json"
    r=json.loads(p.read_bytes())
    v=json.loads((folder/"verified.json").read_bytes())
    path=folder/"fields.npz"
    d=r["device"]
    if (r["plan"]!=digest(w.PLAN) or r["worker"]!=digest(Path(w.__file__))
            or r["source"]!=digest(source) or r["raw"]!=digest(path)
            or r["mesh"]!=m or r["cut"]!=cut or len(r["cpu"])!=1
            or not 0<=r["incident_error"]<=1e-8 or r["active"]!=material["active"]
            or r["original"]!=material["original"] or d!=json.loads((folder/"stage.json").read_bytes())
            or r["meep"]!="1.35.0" or v!={k:x for k,x in r.items() if k not in ("raw","device","s","seconds","KiB")}):
        raise ValueError(p)
    with np.load(path) as a:
        if set(a.files)!={c+str(i) for i in range(4) for c in "EH"} or not all(
                np.iscomplexobj(x) and np.isfinite(x).all() and np.max(abs(x))>0 for x in a.values()):
            raise ValueError(path)
    ok=settled(d,m) and d["energy_limit"]==1e-4 and d["complex_monitor_increment_limit"]==.002
    ok=ok and d["consecutive_required"]==2 and all(t==8*(i+1) for i,(t,e,z) in enumerate(d["history"]))
    return dict(s=r["s"],receipt=digest(p),settled=ok,steps=d["steps"],KiB=r["KiB"],
                incident_error=r["incident_error"],seconds=r["seconds"]),model,column(null["s"])


def straight(wave,ref,c,b):
    mode=b["modes"][0]
    if not (c["eligible"] and mode["ok"] and ref["reference_pass"] and ref["planes_um"]==[9.5,-9.5]
            and c["wavelength_um"]==b["wavelength_um"]==wave):
        raise ValueError("Invalid straight control")
    indices=np.array([c["straight"],mode["index"]])
    h=values([ref["meep_H"],ref["fdtdx_H"]])
    q=2*np.pi*19/wave
    if not np.isfinite(indices).all() or min(abs(h)**2)<=.02 or max(abs(np.angle(np.exp(1j*q*indices)/h)))>.12:
        raise ValueError("Straight reference")
    pred=q*(indices[1]-indices[0])
    actual=np.angle(h[1]/h[0])
    return [pred,actual,np.angle(np.exp(1j*(pred-actual)))]


def score(root,m):
    row,model,n=run(root,m,False)
    s=column(row["s"])
    old=packet("circuit-bend-transfer")[str(m)]
    if m==16:
        cut=run(root,m,True)[0]
        row["control"]=cut
    else:
        cut=packet("circuit-bend-r20")["runs"][3]
        p=Path("datasets/circuit-bend-r20/3-cut/run.json")
        a=json.loads(p.read_bytes())
        if (digest(p)!=cut["receipt"] or a["raw"]!=digest(p.with_name("fields.npz"))
                or a["s"]!=cut["s"] or not settled(a["device"],20)):
            raise ValueError(p)
    ok=row["settled"]
    row.update(null=gates(s,n,ok),cut=gates(s,column(cut["s"]),ok and cut["settled"]),
               mirror=gates(s,column(old["s"])[:,[2,3,0,1]],ok and old["settled"]))
    ports=json.loads((DOC/"hierarchy-straight-referenced.json").read_bytes())
    channels=packet("circuit-junction-prediction")["models"][str(m)]["channels"]
    bands=packet("circuit-gap-phase")["runs"][str(m)]["bands"]
    raw=excess=predicted=phase=""
    null_straight=cut_straight=""
    transport=[]
    residual=[]
    for i,(f,c,b) in enumerate(zip(model["frequency_per_um"],channels,bands,strict=True)):
        wave=1/f
        ref,=[r for r in ports["straight_references"] if
              (r["mesh"],r["launch"],r["wavelength_um"])==(m,"right_upper",wave)]
        pred,actual,error=straight(wave,ref,c,b)
        transport.append([pred,actual,error])
        rows=[p for p in ports["ports"] if p["incoming"]=="right_upper" and p["wavelength_um"]==wave]
        rows.sort(key=lambda p:p["outgoing"])
        if [r["outgoing"] for r in rows]!=["left_lower","left_upper"]:
            raise ValueError("Wrong outputs")
        valid=ok and all(r["comparisons"][f"cross_engine_{m}"]["eligible"] for r in rows)
        base,y=[values([r["amplitudes"][k+str(m)]["signed_device"] for r in rows]) for k in ("meep","fdtdx")]
        np.testing.assert_allclose(base,n[i,:2],rtol=0,atol=1e-8)
        x=s[i,:2]
        raw+=gates(x,y,valid)
        def propagated(a,ready=True):
            return gates(a*np.exp(1j*pred),y,valid and ready and abs(error)<=.12)
        predicted+=propagated(x)
        null_straight+=propagated(base)
        cut_straight+=propagated(column(cut["s"])[i,:2],cut["settled"])
        z=y*np.exp(-1j*actual)
        excess+=gates(x,z,valid)
        for a,t,v in zip(*(project([0,0,*u]) for u in (base,x,z)),strict=True):
            if valid and min(abs(k)**2 for k in (a,t,v))>.02:
                shift=np.angle(t/a)
                e=np.angle(t/v)
                phase+="p" if shift<0 and abs(e)<=.12 else "f"
                residual.append([shift,e])
            else:
                phase+="i"
                residual.append(None)
    return dict(row,raw=raw,excess=excess,predicted=predicted,phase=phase,shift_error=residual,straight=transport,
                null_straight=null_straight,cut_straight=cut_straight)


if __name__=="__main__":
    a,b=[score(Path(sys.argv[1]),m) for m in (16,20)]
    x,y=column(a["s"]),column(b["s"])
    valid=a["settled"] and b["settled"]
    data={"16":a,"20":b,"plan":digest(w.PLAN),"protocol":digest(w.PLAN),"review":digest(Path(__file__)),
          "worker":digest(Path(w.__file__)),
          "mesh":gates(x,y,valid),"mesh_power":(abs(x[:,:2])**2-abs(y[:,:2])**2).tolist() if valid else None,
          "diagnostics":"Same phase prediction on null and cut. Mesh transmission power r16 minus r20.",
          "straight_order":"Predicted and measured FDTDX minus Meep, wrapped error (rad)"}
    with Path(sys.argv[2]).open("xb") as dst:
        dst.write(encoded(data))
