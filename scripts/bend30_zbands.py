"""Independent parity rates for the two full-z controls."""
from hashlib import sha256
import os
from pathlib import Path
import resource
import sys
from time import monotonic

import numpy as np
from scripts import bend30_bands as b, bend30_placement as p, bend30_shift as z

c=z.c
PRED=z.PLAN.with_name("circuit-bend30-z-prediction.json.gz")


def acquire(mp,cfg,q):
    m=z.M
    h=z.offset(q)
    pulse=mp.GaussianSource(cfg["pulse"],fwidth=.085,cutoff=4)
    layout=[]
    sources=[]
    def point(y):
        return mp.Vector3(0,y,h)
    for d,a in ((-.312,1.),(.312,cfg["sign"])):
        verts=[mp.Vector3(x,d+v,h-.125) for x,v in ((-8.25,-.25),(8.25,-.25),(8.25,.25),(-8.25,.25))]
        layout.append(mp.Prism(verts,height=.25,material=mp.Medium(index=3.48)))
        sources.append(mp.Source(pulse,component=mp.Ey,center=point(d),amplitude=a))
    s=mp.Simulation(cell_size=mp.Vector3(1/m,7,4+2/m),resolution=m,dimensions=3,Courant=.5,
        geometry=layout,sources=sources,k_point=mp.Vector3(cfg["k"]),ensure_periodicity=False,
        boundary_layers=[mp.PML(.75,direction=d) for d in (mp.Y,mp.Z)],default_material=mp.Medium(index=1.45))
    times,ey=[],[]
    def record(sim):
        if sim.meep_time()>=110.:
            times.append(sim.meep_time())
            ey.append([sim.get_field_point(mp.Ey,point(y)) for y in (-.312,.312,-1.062,1.062)])
    s.run(mp.at_every(.25,record),until=196.)
    g=s.fields.gv
    if s.timestep()!=392*m or s.fields.dt!=.5/m or (g.nx(),g.ny(),g.nz())!=(1,168,98):
        raise ValueError("Clock or volume")
    fields={k:s.get_array(center=point(0),size=mp.Vector3(0,2.25,1),component=getattr(mp,k),cmplx=True)
            for k in ("Ex","Ey","Ez","Hx","Hy","Hz")}
    s.reset_meep()
    return dict(fields,time=times,Ey_series=ey)


def collect(q,mp=None):
    folder=z.ROOT/f"parity{q}"
    if mp:
        folder.mkdir(parents=True,exist_ok=True)
    cases=list(b.cases(z.M))[2:]
    rows=[]
    for i,k in enumerate(cases):
        key=dict(k,shift=z.offset(q),plan=c.sha(z.PLAN),script=c.sha(Path(__file__)),target="Meep CPU 1.35.0")
        path=folder/f"{i}.json"
        raw=path.with_suffix(".npz")
        if mp and not path.exists():
            begin=monotonic()
            c.native.atomic_archive(raw,**acquire(mp,k,q))
            c.native.atomic_json(path,dict(key=key,raw=c.sha(raw),dt=monotonic()-begin,
                peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cpu=list(os.sched_getaffinity(0))))
        row=c.read(path)
        if row["key"]!=key or c.sha(raw)!=row["raw"] or len(row["cpu"])!=1:
            raise ValueError(path)
        with np.load(raw) as f:
            check=b.verify(f,k)
        if mp:
            print(i,check["failed"],round(row["dt"],2),row["peak"],flush=True)
        rows.append(dict(row,f=check["frequency"],failed=check["failed"]))
    freq=np.array([r["f"] for r in rows])
    fits=[b.invert(freq[i:i+3],[v["k"] for v in cases[i:i+3]],1/cases[i]["pulse"],.00065)
          for i in range(0,len(cases),3)]
    return dict(failed={i:r["failed"] for i,r in enumerate(rows) if r["failed"]},freq=freq.tolist(),
        seconds=sum(r["dt"] for r in rows),peak=max(r["peak"] for r in rows),fits=fits,
        receipt=sha256("".join(c.sha(folder/f"{i}.json") for i in range(len(rows))).encode()).hexdigest())


def forecast():
    study=b.forecast()
    if b.encoded(study)!=b.PRED.read_bytes():
        raise ValueError("Changed original")
    original=study["modes"]["24"]
    paired=p.sweep(z.M)
    baseline=c.read(c.ROOT/"control24.json")
    x=b.column(baseline["s"])[:,:2]
    wave=1/np.array(z.model(0)["frequency_per_um"])
    split=np.array([t["index"] for t in original["bands"]]).reshape(3,2)@[1,-1]
    results=[]
    for q in range(2):
        r=collect(q)
        indices=[v["index"] for v in r["fits"]]
        ok=original["eligible"] and paired["eligible"] and not r["failed"] and all(
            v["interpolation"] for v in r["fits"])
        if ok:
            repeat=[]
            for i in range(12*q,12*q+6):
                with np.load(c.ROOT/f"offset24/{i}.npz") as f:
                    repeat.append(b.verify(f,list(b.cases(z.M))[8+i%6])["frequency"])
            df=max(abs(np.array(r["freq"][6:12])-repeat))
            phase=2*np.pi*19/1.55*max(abs(np.array(indices[2:4])-paired["indices"][2*q]))
            r.update(frequency_error=df,phase_error=phase)
            ok=df<=2e-5 and phase<=.12
        if ok:
            diff=np.array(indices).reshape(3,2)@[1,-1]
            r["models"]=b.predict(x,diff-split,wave,split)
        r["eligible"]=bool(ok)
        results.append(r)
    return dict(plan=c.sha(z.PLAN),script=c.sha(Path(__file__)),placement=paired["digest"],
                order="q=0,1. Models scaled, parallel-only, unchanged. Frequency then cross/bar.",cases=results)


if __name__=="__main__":
    if sys.argv[1:]:
        mp=c.solver()
        mp.verbosity(0)
        print(collect(int(sys.argv[1]),mp))
    else:
        data=b.encoded(forecast())
        if PRED.exists():
            if PRED.read_bytes()!=data:
                raise ValueError("Prediction")
        else:
            with PRED.open("xb") as f:
                f.write(data)
