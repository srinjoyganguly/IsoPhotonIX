"""Where does the cross-mesh through phase depart from the straight 19 µm rule?

Repeat the original opposite launch on meshes 16,20,24, exact mask and clock.
Require all four signed native port arrays byte-identical, and original and
augmented runs settled at the original steps. Sample Ey and Hz separately,
arithmetic mean of the native DFT array in a 125 nm square at each rail
centre at every cut, including x=0. In order of decreasing x partition
the 19 µm into four straight lengths of .75, four bends of 3, two gaps
of 2. Compute upper plus/minus lower (even/odd) and complex ratios for
each segment. Use all three wavelengths. No amplitude weighting or fits.

Each parity amplitude must exceed .02 relative to the input upper sample.
Require Ey and Hz phase advances within .12 rad on every segment, and
the full endpoint ratios within .12 rad of the original MPB bar ± cross.
Withhold the second 9.5 µm. Predict its phase by repeating the first half.
Require each parity within .12 rad per mesh and for each coarse to fine
change. Compare the predicted full change with the known MPB change.
Always wrap differences. Endpoints and raw failures known. Do not correct
a transmission or claim independent devices, spatial separation of modes
or absence of reflections.

For every mesh pair subtract the measured straight H change per µm times
axial length from the signed change per segment. Use the same 19 µm branch
as bend30_path. Sum by region, wrapping only the total for each region.
Primary hypothesis for the 20 to 24 discrepancy: in both fields, all
frequencies and parities, the bends alone explain the excess MPB change
to .12 rad, and straight and gap contributions individually stay within
.12 rad. Score gap-only and unchanged separately. Every check above
for the pair and both constituent meshes is required. Report all misses.
"""
import gzip
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scripts import review_bend30 as prior

c=prior.c
ROOT=c.ROOT/"cuts"
X=np.array([9.5,8.75,5.75,3.75,.75,0.,-.75,-3.75,-5.75,-8.75,-9.5])
Y=[1.25,1.25,.312,.312,1.25,1.25,1.25,.312,.312,1.25,1.25]


def sources(m):
    if m not in (16,20,24):
        raise ValueError(m)
    cfg=c.model()
    if m==24:
        if c.sha(c.PLAN.with_name("circuit-bend30.json.gz"))!="f68e2c6a99993ee13fff13aa88331c56d0fd80edf414908f56d33b133a0eadb4":
            raise ValueError("Prior")
        p=c.ROOT/"device24"
        v=prior.packet("circuit-bend30")["stages"]["24"]
        row=c.read(p/"stage.json")
        t=row["stage"]
        ref=c.ROOT/"ref24"
        raw=ref/"fields.npz"
        mask=c.ROOT/"mask24"
        info=c.read(mask/"material.json")
        if (c.sha(p/"stage.json")!=v["device"][0] or c.sha(ref/"stage.json")!=v["reference"][0]
            or c.sha(raw)!=c.read(ref/"stage.json")["raw"]
            or c.sha(mask/"material.json")!=row["key"]["masks"][2]):
            raise ValueError("Stage")
        file=mask/"structure.h5.gz"
    else:
        _,raw,_,file,info=c.parent.inputs(m,False)
        p=Path("datasets/circuit-bend-opposite")/str(m)
        row=c.read(p/"run.json")
        t=row["device"]
        if c.sha(p/"run.json")!=prior.packet("circuit-bend-opposite")[str(m)]["receipt"]:
            raise ValueError("Opposite")
    old=p/"fields.npz"
    if not c.parent.settled(t,m) or c.sha(old)!=row["raw"]:
        raise ValueError("Device")
    return cfg,raw,file,info,old,t["steps"]


def key(mp,m):
    return dict(c.key(mp,24),mesh=m,worker=c.sha(Path(__file__)))


def acquire(m):
    mp=c.solver()
    mp.verbosity(0)
    from meep.simulation import FluxData
    cfg,raw,file,info,old,steps=sources(m)
    folder=ROOT/str(m)
    folder.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=folder) as tmp:
        mask=Path(tmp)/"structure.h5"
        with mask.open("xb") as f,gzip.open(file) as g:
            shutil.copyfileobj(g,f)
        if c.sha(mask)!=info["file"]:
            raise ValueError("Different tensor")
        class Restored:
            def __getattr__(self,name):
                return getattr(mp,name)

            def Simulation(self,**kw):
                kw["geometry"]=[]
                sim=mp.Simulation(**kw)
                sim.load(tmp,load_fields=False)
                return sim
        s,mon=c.native.build_simulation(mp if m==24 else Restored(),cfg,3,m,False)
        if m==24:
            s.load_structure(str(mask))
        c.parent.w.probe(mp,s,info["checks"])
    with np.load(raw) as a:
        tag="3" if m==24 else ""
        s.load_minus_flux_data(mon[3],FluxData(E=a["E"+tag],H=a["H"+tag]))
    for j,(x,y) in enumerate(zip(X,Y,strict=True)):
        for i,sy in enumerate((y,-y)):
            v=mp.FluxRegion(center=mp.Vector3(x,sy),size=mp.Vector3(0,.125,.125),direction=mp.X)
            mon[10+2*j+i]=s.add_flux(1/1.55,.04,3,v,decimation_factor=1)

    class Target:
        def __getattr__(self,name):
            return getattr(s,name)

        def run(self,*args,until):
            s.run(*args,until=lambda sim:sim.timestep()>=steps)
    c.save(Target(),mon,folder,key(mp,m))
    with np.load(old) as a:
        reads=c.data(s,mon)
        print("All ports identical",all(a[k].tobytes()==reads[k].tobytes() for k in a.files),flush=True)
    means=np.array([[[s.get_dft_array(mon[p],a,i).mean() for i in range(3)] for a in (mp.Ey,mp.Hz)]
                    for p in range(10,32)])
    if not np.isfinite(means).all():
        raise ValueError("Invalid sample")
    path=folder/"cuts.npz"
    if not path.exists():
        c.native.atomic_archive(path,means=means)
    with np.load(path) as a:
        np.testing.assert_array_equal(a["means"],means)
    s.reset_meep()


if __name__=="__main__":
    acquire(int(sys.argv[1]))
