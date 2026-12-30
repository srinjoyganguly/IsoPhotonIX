"""Fixed-pitch placement contrasts on the 1550 nm mode pair."""
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys
from time import monotonic

import numpy as np
from scripts import bend30_bands as b, bend30_clock as c

PLAN=c.PLAN.with_name("circuit-bend30-placement-protocol.json")
OFFSETS=((0,0),(1,0),(0,1),(1,1),(-1,0),(0,-1),(-1,-1))


def arguments(m):
    if c.sha(b.PRED)!=c.read(PLAN)["forecast"] or b.encoded(b.forecast())!=b.PRED.read_bytes():
        raise ValueError("Inputs")
    ks=list(b.cases(m))[8:14]
    if len(ks)!=6 or any(1/k["pulse"]!=1.55 for k in ks):
        raise ValueError("1550 nm")
    for pad in (0,1):
        for u,v in OFFSETS[:4 if pad else 7]:
            for k in ks:
                yield dict(k,u=u,v=v,pad=pad)


def acquire(mp,cfg):
    m=cfg["mesh"]
    z=cfg["v"]/(2*m)
    y=cfg["u"]/(2*m)
    pad=2*cfg["pad"]/m
    pulse=mp.GaussianSource(cfg["pulse"],fwidth=.085,cutoff=4)
    layout=[]
    sources=[]
    def centre(p):
        return mp.Vector3(0,y+p,z)
    for d,a in ((-.312,1.),(.312,cfg["sign"])):
        verts=[mp.Vector3(x,d+y+h,z-.125) for x,h in ((-8.25,-.25),(8.25,-.25),(8.25,.25),(-8.25,.25))]
        layout.append(mp.Prism(verts,height=.25,material=mp.Medium(index=3.48)))
        sources.append(mp.Source(pulse,component=mp.Ey,center=centre(d),amplitude=a))
    s=mp.Simulation(cell_size=mp.Vector3(1/m,7+pad,4+pad),resolution=m,dimensions=3,Courant=.5,
        geometry=layout,sources=sources,k_point=mp.Vector3(cfg["k"]),ensure_periodicity=False,
        boundary_layers=[mp.PML(.75,direction=d) for d in (mp.Y,mp.Z)],default_material=mp.Medium(index=1.45))
    t,e=[],[]
    def record(sim):
        if sim.meep_time()>=110.:
            t.append(sim.meep_time())
            e.append([sim.get_field_point(mp.Ey,centre(p)) for p in (-.312,.312,-1.062,1.062)])
    s.run(mp.at_every(.25,record),until=196.)
    grid=s.fields.gv
    if (s.timestep()!=392*m or s.fields.dt!=.5/m or
            (grid.nx(),grid.ny(),grid.nz())!=(1,7*m+2*cfg["pad"],4*m+2*cfg["pad"])):
        raise ValueError("Clock")
    fields={k:s.get_array(center=centre(0),size=mp.Vector3(0,2.25,1),component=getattr(mp,k),cmplx=True)
            for k in ("Ex","Ey","Ez","Hx","Hy","Hz")}
    s.reset_meep()
    return dict(fields,time=t,Ey_series=e)


def sweep(m,mp=None):
    folder=c.ROOT/f"offset{m}"
    if mp:
        folder.mkdir(exist_ok=True)
    rows=[]
    for i,k in enumerate(arguments(m)):
        key=dict(k,plan=c.sha(PLAN),script=c.sha(Path(__file__)),target="Meep CPU 1.35.0")
        path=folder/f"{i}.json"
        raw=path.with_suffix(".npz")
        if mp and not path.exists():
            begin=monotonic()
            c.native.atomic_archive(raw,**acquire(mp,k))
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
    fits=[b.invert(freq[i:i+3],[r["key"]["k"] for r in rows[i:i+3]],1.55,.00065)
          for i in range(0,len(rows),3)]
    pred=json.loads(gzip.decompress(b.PRED.read_bytes()))["modes"][str(m)]
    old=[v["index"] for v in pred["bands"][2:4]]
    def repeats(a,expected):
        matrix=np.asarray(a).reshape(11,-1)
        return np.abs(np.vstack((matrix[0]-expected,matrix[4:7]-matrix[1:4],matrix[7:]-matrix[:4]))).max()
    variation=repeats(freq,pred["frequencies"][8:14])
    failed={i:r["failed"] for i,r in enumerate(rows) if r["failed"]}
    result=dict(failed=failed,seconds=sum(r["dt"] for r in rows),peak=max(r["peak"] for r in rows),
        frequency=variation,hull=[i for i,v in enumerate(fits) if not v["interpolation"]],eligible=False,
        digest=sha256("".join(c.sha(folder/f"{i}.json") for i in range(len(rows))).encode()).hexdigest())
    if result["hull"]:
        return dict(result,frequencies=freq.tolist(),indices=[v["index"] for v in fits])
    indices=np.array([v["index"] for v in fits]).reshape(-1,2)
    phase=2*np.pi*19/1.55*repeats(indices,old)
    return dict(result,indices=indices.tolist(),phase=phase,
                eligible=bool(pred["eligible"] and not failed and variation<=2e-5 and phase<=.12))


def contrast(a,b):
    gap=np.asarray(a)-np.asarray(b)
    coeff=np.kron([[1,1],[1,-1]],[[1,1],[1,-1]])@gap/4
    paired=np.array(a)-np.array(b)[[2,3,0,1]]
    return dict(coeff=coeff.tolist(),paired=paired.tolist(),dominant=bool(coeff[2]>sum(abs(coeff[[0,1,3]]))),
                halved=bool(gap[0]!=0 and max(abs(paired))<=abs(gap[0])/2))


def result():
    runs=[sweep(m) for m in (24,28)]
    checks=[]
    if all(not r["hull"] for r in runs):
        for i in [0,7]:
            checks.append(contrast(*(np.array(r["indices"][i:i+4])@[1,-1] for r in runs)))
    return dict(plan=c.sha(PLAN),worker=c.sha(Path(__file__)),runs=runs,checks=checks,
                accepted=bool(all(r["eligible"] for r in runs) and checks and
                              all(d["halved"] and d["dominant"] for d in checks)))


if __name__=="__main__":
    arg=sys.argv[1]
    if arg in ("24","28"):
        mp=c.solver()
        mp.verbosity(0)
        print(sweep(int(arg),mp))
    else:
        data=b.encoded(result())
        with Path(arg).open("xb") as f:
            f.write(data)
