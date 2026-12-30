"""Closed finite-aperture power balance, reusing both registered axial monitors."""
import gzip
import json
import sys
from unittest.mock import patch

from scripts import decimate_weak30 as d
from scripts.decimate_weak30 import m

PLAN=m.DOC/"vector-eme-weakwall30-plan.json"
SOURCE=m.DOC/"vector-eme-weakdft30.json.gz"
base=d.bind


def bind(r):
    ref,_,key=base(r)
    rule=m.read(PLAN)
    if m.sha(d.__file__)!=rule["driver"] or m.sha(SOURCE)!=rule["source"]:
        raise ValueError("Changed decimation study")
    return ref,m.ROOT/f"wall-{r}",dict(key,wall=m.sha(__file__),rule=m.sha(PLAN))


def faces(sim):
    import meep as mp
    for i in (1,2):
        for sign in (-1,1):
            center=[0,0,0]
            center[i]=2.5*sign
            size=[2.5,5,5]
            size[i]=0
            wall=mp.FluxRegion(center=mp.Vector3(*center),size=mp.Vector3(*size),
                               weight=sign,direction=(mp.X,mp.Y,mp.Z)[i])
            yield sim.add_flux(1/1.55,0,1,wall,decimation_factor=1)


def prior():
    a=json.loads(gzip.decompress(SOURCE.read_bytes()))
    if not all(a[k]["ok"] for k in ("r32","r40")) or a["r40"]["each"][1]<=1.005:
        raise ValueError("Not triggered")
    return a


def drive(r,resume):
    import meep as mp
    prior()
    _,folder,key=bind(r)
    monitors=[]
    sides=[]
    class Run(mp.Simulation):
        def init_sim(self,*args,**kw):
            if not monitors:
                monitors.extend(faces(super()))
            return super().init_sim(*args,**kw)

        def run(self,*args,**kw):
            super().run(*args,**kw)
            for v in monitors:
                if v.E.get_decimation_factor()!=1 or v.H.get_decimation_factor()!=1:
                    raise ValueError("Stride")
            sides.append([mp.get_fluxes(v)[0] for v in monitors])
    with patch.object(d,"bind",bind),patch.object(mp,"Simulation",Run):
        d.drive(r,resume)
    m.save(folder/"walls.json",dict(key=key,record=m.sha(folder/"record.json"),sides=sides))


def read(r):
    import numpy as np
    _,folder,key=bind(r)
    row=m.read(folder/"walls.json")
    if row["key"]!=key or row["record"]!=m.sha(folder/"record.json"):
        raise ValueError("Changed side record")
    with patch.object(d,"bind",bind):
        ctrl=d.read(r)
    with np.load(folder/"each.npz") as u:
        axial=u["net"]
    balance=np.column_stack([axial*[-1,1],row["sides"]])/axial[:,:1]
    closure=balance.sum(axis=1)
    mirror=np.max(abs(balance[:,2::2]-balance[:,3::2]))
    ref=prior()[f"r{r}"]
    delta=max(abs(balance[:,1]-ref["each"]))
    ok=ctrl["ok"] and delta<=1e-8 and mirror<=1e-8 and max(abs(closure))<=.0002
    return dict(sha=m.sha(folder/"walls.json"),flux=balance.tolist(),closure=closure.tolist(),
                mirror=mirror,repeat=delta,closed=bool(ok))


if __name__=="__main__":
    if sys.argv[1]=="review":
        a,b=map(read,(32,40))
        out=dict(plan=m.sha(PLAN),driver=m.sha(__file__),r32=a,r40=b,
                 accounted=a["closed"] and b["closed"] and sum(b["flux"][-1][2:])<-.005)
        blob=json.dumps(out,allow_nan=False,separators=(",",":")).encode()
        p=m.DOC/"vector-eme-weakwall30.json.gz"
        if p.exists():
            if gzip.decompress(p.read_bytes())!=blob:
                raise ValueError("Changed balance")
        else:
            with p.open("xb") as f:
                f.write(gzip.compress(blob,mtime=0))
        print(blob.decode())
    else:
        drive(int(sys.argv[1]),sys.argv[2:]==["--resume"])
