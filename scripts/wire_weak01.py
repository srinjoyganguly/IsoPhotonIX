"""Inject the signed discrete E and H through their own staggered currents."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scripts import sheet_pilot_weak01 as pilot, modal_weak01 as modal
from scripts.modal_weak01 import f,g

PLAN = "4b8aca9835d5fa08578b9fa70a4c06543177a46728196d7812f9e732376a8d4e"
ROOT = Path("datasets/weak01/sheet")
X = -1.875


def packet(s,r,w,row):
    fields = modal.profile(s,r,w,row["large"])
    beta = g.K*row["large"]["n"]
    half = beta/(2*r)
    ey,ez,hy,hz = fields
    return pilot.sheets(ey,ez,hy/np.cos(half),hz/np.cos(half),np.exp(-1j*half))


class Sample:
    def __init__(self,r,values):
        self.r,self.values = r,values
        self.seen = np.zeros(values.shape,bool)
        self.error = 0.
        self.exterior = 0

    def __call__(self,p):
        u,v = self.values.shape
        y,z = p.y*self.r+(u-1)/2,p.z*self.r+(v-1)/2
        i,j = round(y),round(z)
        self.error = max(self.error,abs(i-y),abs(j-z),abs(p.x*self.r))
        if 0<=i<u and 0<=j<v:
            self.seen[i,j] = True
            return complex(self.values[i,j])
        self.exterior += 1
        return 0j

    def control(self):
        def core(n):
            t = np.arange(n)-(n-1)/2
            return (t>1)&(t<2.5*self.r-1)
        u,v = self.values.shape
        missing = int((~self.seen & np.outer(core(u),core(v))).sum())
        if self.error>1e-9 or missing or self.exterior:
            raise ValueError(("Source support",self.error,missing))
        return [int(self.seen.sum()),self.exterior,self.error]


def setup(mp,r,values,widths):
    from measure_vector_step_meep import FREQ,CLAD
    if abs(FREQ*2*np.pi/g.K-1)>1e-14 or g.B!=CLAD or not g.C>CLAD>0:
        raise ValueError("Wavelength or cladding")
    ops = [Sample(r,v) for v in values]
    cs = [mp.Ey,mp.Ez,mp.Hy,mp.Hz]
    pos = [mp.Vector3(X-.5/r if j>=2 else X) for j in range(4)]
    size = mp.Vector3(0,5,5)
    src = [mp.Source(mp.GaussianSource(FREQ,fwidth=.22,cutoff=3.5),component=c,
                     center=x,size=size,amp_func=a) for c,x,a in zip(cs,pos,ops)]
    sim = mp.Simulation(cell_size=mp.Vector3(6,6,6),resolution=r,Courant=.5,k_point=mp.Vector3(),
            default_material=mp.Medium(epsilon=CLAD),eps_averaging=True,sources=src,
            symmetries=[mp.Mirror(mp.Y),mp.Mirror(mp.Z)],
            boundary_layers=[mp.PML(h,direction=d) for h,d in zip((.625,.5,.5),(mp.X,mp.Y,mp.Z))],
            **f.model.geometry(mp,r,tuple(w/1000 for w in widths)))

    def observe():
        sim.init_sim()
        if not np.isclose(sim.fields.dt,.5/r,rtol=0,atol=1e-15):
            raise ValueError("Time step")
        data = [sim.get_source(c,center=x,size=size) for c,x in zip(cs,pos)]
        scales = [np.linalg.norm(a) for a in data]
        if not all(v>0 and np.isfinite(v) for v in scales):
            raise ValueError(("Source norm",scales))
        return dict(support=[a.control() for a in ops],norm=scales),data
    return sim,observe


def protocol(s):
    from scripts import trace_weak01 as trace
    m = s.m
    rule = m.DOC/"sheet-weak01.json"
    previous = m.DOC/"trace-weak01.json.gz"
    record = json.loads(gzip.decompress(previous.read_bytes()))
    conf = m.read(rule)
    if (m.sha(rule)!=PLAN or any(m.sha(p)!=v for p,v in conf["pins"].items()) or
        record["plan"]!=trace.PLAN or record["worker"]!=m.sha(trace.__file__) or not record["passed"]):
        raise ValueError("Protocol")
    return f.controls(s)


def static(mp,s,row,new):
    m = s.m
    r,w = row["mesh"],row["width"]
    base = ROOT/f"r{r}"
    if new:
        base.mkdir(exist_ok=True,parents=True)
    marker,raw = [base/f"currents-{w}.{ext}" for ext in ("json","npz")]
    key = dict(r=r,w=w,plan=PLAN,source=m.sha(__file__),profile=row["large"]["id"])
    values = packet(s,r,w,row)
    if new and not marker.exists():
        sim,observe = setup(mp,r,values,(w,w))
        try:
            report,data = observe()
        finally:
            sim.reset_meep()
        with raw.open("xb") as stream:
            np.savez_compressed(stream,*values,*data)
        m.save(marker,dict(key=key,data=m.sha(raw),report=report))
    info = m.read(marker)
    if info["key"]!=key or info["data"]!=m.sha(raw):
        raise ValueError("Profile receipt")
    with np.load(raw) as data:
        for i,v in enumerate(values):
            np.testing.assert_array_equal(v,data[f"arr_{i}"])
        arrays = [data[f"arr_{i}"] for i in range(4,8)]
    return values,arrays,info["report"],m.sha(marker)


if __name__=="__main__":
    with f.model.session() as (mp,s,_,_):
        if sys.argv[1:] not in (["new"],["verify"]):
            raise ValueError("Command")
        d = protocol(s)
        for row in d["rows"]:
            print(static(mp,s,row,sys.argv[1:]==["new"])[2:])
