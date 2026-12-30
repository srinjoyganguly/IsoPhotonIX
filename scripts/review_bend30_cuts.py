"""Separate straight, curved and coupled lengths in the registered parity test."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts import bend30_cuts as worker, bend30_path as path

c,r=worker.c,worker.prior
OUT=c.PLAN.with_name("circuit-bend30-cuts.json.gz")
L=-np.diff(worker.X)


def summary(phase):
    """Count, worst magnitude, and all failed indices (C order)."""
    a=abs(phase)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite phase")
    return [a.size,float(np.max(a)),np.flatnonzero(a>.12).tolist()]


def samples(v,mpb):
    if v.shape!=(22,2,3) or not np.isfinite(v).all():
        raise ValueError("Samples")
    # (cut, parity, component, frequency)
    x,y=v[::2],v[1::2]
    z=np.stack((x+y,x-y),axis=1)
    if not np.all(abs(x[0])>0):
        raise ValueError("No input")
    minimum=float(np.min(abs(z/x[0])))
    if minimum<=.02:
        raise ValueError("Weak sample")
    seg=z[1:]/z[:-1]
    first=z[5]/z[0]
    second=z[-1]/z[5]
    gate=dict(eh=summary(np.angle(seg[:,:,0]/seg[:,:,1])),
        endpoint=summary(np.angle(z[-1]/z[0]/mpb)),half=summary(np.angle(first/second)))
    return gate,minimum,(seg,first,mpb)


def compare(a,b,change):
    if change.shape!=(3,) or not np.isfinite(change).all():
        raise ValueError("Bad branch")
    # Ratio of complex changes. Preserve the 19 µm denominator even on the bends.
    d=b[0]/a[0]
    h=np.exp(1j*change)
    excess=b[2]/a[2]/h
    e=d/np.exp(1j*L[:,None,None,None]*change/19)
    left=np.prod(d[5:],axis=0)
    first=b[1]/a[1]
    base,bend,gap=[np.prod(e[L==width],axis=0) for width in (.75,3.,2.)]
    np.testing.assert_allclose(base*bend*gap,first*left/h,atol=1e-11,rtol=1e-11)
    terms=dict(straight=base,bend=bend,gap=gap,excess=excess,half=first/left,
               double=first**2/h/excess,bend_error=bend/excess,gap_error=gap/excess)
    phases={k:np.angle(v) for k,v in terms.items()}
    scores={k:summary(v) for k,v in phases.items() if k!="bend"}
    # Detailed signed arrays retained without rounding in the local report.
    return scores,phases


def archived(m,f):
    k=str(m)
    if m<24:
        row=r.packet("circuit-bend-opposite")[k]
        a=r.packet("circuit-junction-prediction")["models"][k]["channels"]
        bands=[v for b in a for v in b["parities"]]
        refs=c.read(path.DOC/"hierarchy-straight-referenced.json")["straight_references"]
        h=[]
        for freq in f:
            ref,=[x for x in refs if x["mesh"]==m and x["launch"]=="right_upper"
                  and x["wavelength_um"]==1/freq and x["reference_pass"]]
            h.append(ref["meep_H"])
    else:
        row=r.packet("circuit-bend30")["stages"][k]
        h=row["H"]
        bands=r.packet("circuit-bend30-prediction")["modes"][k]["bands"]
    mean=np.array([v["index"] for v in bands]).reshape(3,2).mean(axis=1)
    cross,bar=r.column(row["s"])[:,:2].T
    return np.array(h)@[1,1j],2*np.pi*f*mean,np.stack((bar+cross,bar-cross))[:,None,:]


def replay(m,mp,archive):
    # Restore only the monitors on the identical empty lattice.
    s=mp.Simulation(cell_size=mp.Vector3(*c.model()["cell"]),resolution=m,
        sources=[mp.Source(mp.ContinuousSource(1.),mp.Ey,center=mp.Vector3())],
        boundary_layers=[mp.PML(.75)],symmetries=[mp.Mirror(mp.Z)])
    s.init_sim()
    mon={}
    for i in range(22):
        xyz=mp.Vector3(worker.X[i//2],(-1)**i*worker.Y[i//2])
        v=mp.FluxRegion(center=xyz,size=mp.Vector3(0,.125,.125),direction=mp.X)
        mon[i+10]=s.add_flux(1/1.55,.04,3,v,decimation_factor=1)
    with np.load(archive) as a:
        c.restore(s,mon,a)
    v=[[[s.get_dft_array(g,k,j).mean() for j in range(3)] for k in (mp.Ey,mp.Hz)] for g in mon.values()]
    s.reset_meep()
    return np.array(v)


def trial(m,mp,f):
    home=worker.ROOT/str(m)
    old,steps=worker.sources(m)[-2:]
    stage=r.stage(home,worker.key(mp,m))
    with np.load(old) as a,np.load(home/"fields.npz") as b:
        same=(steps==stage[1] and len(a.files)==8 and len(b.files)==52 and
            all(a[k].dtype==b[k].dtype and a[k].shape==b[k].shape and
                a[k].tobytes()==b[k].tobytes() for k in a.files))
    h,rate,mpb=archived(m,f)
    with np.load(home/"cuts.npz") as q:
        np.testing.assert_array_equal(q["means"],replay(m,mp,home/"fields.npz"))
        tests,minimum,signals=samples(q["means"],mpb)
    passed=same and all(not s[2] for s in tests.values())
    return dict(stage=stage,cuts=c.sha(home/"cuts.npz"),minimum=minimum,
                identical=same,tests=tests,passed=passed),(h,rate,signals)


def report(mp):
    source=OUT.with_name("circuit-bend30-path.json.gz")
    if c.sha(source)!="680a2ebce8cadb967ac6ec51c5a065d5edbafba1c776c030946c1bada0d880b9":
        raise ValueError("Geometry")
    prior=path.study()
    if prior!=json.loads(gzip.decompress(source.read_bytes())):
        raise ValueError("Parent")
    f=np.asarray(c.model()["frequency_per_um"])
    meshes={}
    data={}
    for m in (16,20,24):
        meshes[m],data[m]=trial(m,mp,f)
    pairs={}
    details={}
    for i,j in ((16,20),(16,24),(20,24)):
        k=f"{i}/{j}"
        a,b=data[i],data[j]
        guess=19*(b[1]-a[1])
        offset=np.angle(b[0]/a[0]*np.exp(-1j*guess))
        if max(abs(offset))>np.pi/2 or abs(max(abs(offset))-prior["pairs"][k][0])>1e-11:
            raise ValueError("Branch")
        scores,signed=compare(a[2],b[2],guess+offset)
        passes=lambda *keys: all(not scores[x][2] for x in keys)
        ready=meshes[i]["passed"] and meshes[j]["passed"] and passes("half","double")
        pairs[k]=dict(tests=scores,ready=ready,bend_supported=ready and passes("straight","gap","bend_error"))
        details[k]={name:a.tolist() for name,a in signed.items()}
    return dict(sampler=c.sha(Path(worker.__file__)),review=c.sha(Path(__file__)),parent=c.sha(source),
        order="Test rows = count, worst rad, failed flat indices. Shape (2 parities +/-, "
            "2 fields Ey Hz, 3 frequencies in model order). EH (10,2,3). Excess (2,1,3). "
            "double predicts full MPB parity change from the first half.",
        meshes=meshes,pairs=pairs),details


if __name__=="__main__":
    result,details=report(c.solver())
    for p,x in [(worker.ROOT/"signed.json",details),(OUT,result)]:
        content=json.dumps(x,separators=(",",":"),allow_nan=False).encode()
        if sys.argv[1]=="write":
            with p.open("xb") as f:
                f.write(gzip.compress(content,mtime=0) if p==OUT else content)
        elif (gzip.decompress(p.read_bytes()) if p==OUT else p.read_bytes())!=content:
            raise ValueError(p)
    print(result)
