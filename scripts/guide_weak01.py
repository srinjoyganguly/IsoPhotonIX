"""Isolate axial phase variation with a fixed interface and aligned core."""
from hashlib import sha256
import gzip
import json
import sys
from unittest.mock import patch
import numpy as np

from scripts import phase_weak01 as p
from scripts.phase_weak01 import g

PLAN = "bcbd719111f4223acd71383e037eb1e8f333fc2f42b29f4e73d3096e877f9e87"
ROOT = p.model.ROOT.parent/"guide"
LEVELS = (100,200,300,400,500)


def axis(r,L,slow):
    x = list(np.arange(int(np.ceil(.4*r))+1)/r)
    h = 1/r
    while x[-1]<L/2:
        h = min(h*(1.018 if slow else 1.025),.04 if slow else .05)
        x.append(L/2 if x[-1]+1.4*h>=L/2 else x[-1]+h)
    return np.array(x)


def case(s,r,w,L,slow,new):
    from check_third_meep_source import joint,external
    from scipy.interpolate import RegularGridInterpolator
    m = s.m
    x = axis(r,L,slow)
    k = 4*r*np.sin(g.K/(4*r))
    stem = ROOT/f"{r}-{w}-{L}-{int(slow)}"
    raw,mark = [stem.with_suffix(q) for q in (".npz",".json")]
    key = dict(plan=PLAN,worker=m.sha(__file__),inputs=[r,w,L,slow])
    if new and not mark.exists():
        print("Guide",key["inputs"],len(x)-1,flush=True)
        with patch.object(g,"K",k):
            sol = g.yee(w/1000,x,x)
        with raw.open("xb") as f:
            np.savez_compressed(f,x=x,E=sol["E"],H=sol["H"])
        m.save(mark,dict(key=key,sha=m.sha(raw),real=sol["index"].real,imag=sol["index"].imag,
                         area=sol["area"],power=sol["flux"]))
    d = m.read(mark)
    if d["key"]!=key or d["sha"]!=m.sha(raw):
        raise ValueError("Guide identity")
    with np.load(raw) as f:
        np.testing.assert_array_equal(f["x"],x)
        ey,ez = np.split(f["E"],3)[1:]
        hz,mhy = np.split(f["H"],2)
    t = np.arange(-50,51)/20
    pts = tuple(np.meshgrid(abs(t),abs(t),indexing="ij"))
    def sample(a,j):
        axes = (g.mid(x),x[:-1])
        q = RegularGridInterpolator(axes[::-1] if j else axes,a.reshape(len(x)-1,-1),
                                    fill_value=0,bounds_error=False)
        return q(pts)*(np.sign(t) if j else np.sign(t)[:,None])
    field = joint(p.tangential(sample,ey,ez,hz,mhy))
    refs = [[joint(q) for q in external(path,w/1000,t)] for path in (m.EME,s.z.REF)]
    overlap = abs(np.asarray(refs).conj()@field)
    match = min(overlap[:,2])
    gap = min(overlap[:,2]-overlap[:,:2].max(axis=1))
    with patch.object(g,"K",k):
        (a,b,_),scale,*_ = s.q.s.blocks(x,x,w/1000,False)
    u,v = np.r_[ey,ez]*scale,np.r_[hz,mhy]*scale
    area = d["area"]-w*.00022
    np.testing.assert_allclose(2*u@v,d["power"],rtol=1e-12,atol=0)
    beta = k*d["real"]
    residual = max(np.linalg.norm(i-j)/np.linalg.norm(j) for i,j in ((a@v,beta*u),(b@u,beta*v)))
    n = 2*r*np.arcsin(beta/(2*r))/g.K
    passed = (d["power"]>0 and abs(area)<=1e-12 and abs(d["imag"])<=1e-12
              and residual<=1e-7 and match>=.95 and gap>=.05 and n>np.sqrt(g.B))
    return dict(id=m.sha(mark),n=n,match=match,gap=gap,error=residual,area=area,flux=d["power"],
                imaginary=d["imag"],points=len(x)-1,ok=bool(passed))


def evaluate(samples,indices,face):
    # Axes in increasing pitch resolution, then box size, then width.
    if samples.shape!=(len(LEVELS),2,2) or not np.isfinite(samples).all():
        raise ValueError("Incomplete phase series")
    errors = samples-indices
    boxes = samples[:,1]-samples[:,0]
    drift = np.diff(samples,axis=0)
    beta = g.K*samples
    matrix = face*np.exp(20j*(beta[...,None]+beta[...,None,:]))
    phase = abs(np.diff(matrix,axis=0)).max(axis=(2,3))
    ok = (abs(boxes).max()<=8e-5 and abs(errors[-1]).max()<=8e-5
          and abs(drift[-2:]).max()<=8e-5 and phase[-2:].max()<=.02)
    return dict(errors=errors.tolist(),boxes=boxes.tolist(),drift=drift.tolist(),
                propagation=phase.tolist(),limits=bool(ok))


def study(s,cmd):
    m = s.m
    plan = m.DOC/"guide-weak01.json"
    src = m.DOC/"map-weak01.json.gz"
    conf = m.read(plan)
    if (m.sha(plan)!=PLAN or [m.sha(v) for v in (src,p.model.__file__,p.__file__)]!=[
            conf["map"],conf["model"],conf["original"]]):
        raise ValueError("Protocol")
    prior = json.loads(gzip.decompress(src.read_bytes()))
    if not prior["controls"] or prior["converged"]:
        raise ValueError("Trigger")
    ROOT.mkdir(exist_ok=True)
    collected = []
    def get(r,w,L,slow=False):
        d = case(s,r,w,L,slow,cmd==str(r) or (r in (32,40) and cmd=="low"))
        collected.append(d)
        return d["n"]
    low = [get(v["mesh"],v["width"],L)-v[k]["n"] for v in prior["rows"]
           for L,k in ((8,"small"),(10,"large"))]
    print("Uniform differences",low,flush=True)
    if max(map(abs,low))>8e-5 or not all(v["ok"] for v in collected):
        if cmd=="low":
            from scripts.review_weaksolid30 import archive
            archive(dict(plan=PLAN,worker=m.sha(__file__),cases=collected,uniform=low,passed=False),
                    m.DOC/"guide-weak01.json.gz")
        raise ValueError("Low mesh controls")
    if cmd=="low":
        return
    if cmd!="review":
        r = int(cmd)
        if r not in LEVELS:
            raise ValueError("Resolution")
        for L in (8,10):
            for w in s.W:
                print(L,w,get(r,w,L),flush=True)
        if r>=400:
            for w in s.W:
                print("Exterior",w,get(r,w,10,True),flush=True)
        return
    samples = np.array([[[get(r,w,L) for w in s.W] for L in (8,10)] for r in LEVELS])
    exterior = np.array([[get(r,w,10,True) for w in s.W] for r in LEVELS[-2:]])-samples[-2:,1]
    grid = m.DOC/"vector-eme-weakgrid30.json.gz"
    ref = json.loads(gzip.decompress(grid.read_bytes()))["levels"][-1]
    real,imag = ref["face_common"]
    out = evaluate(samples,np.array(ref["beta"][0])/g.K,np.array(real)+1j*np.array(imag))
    digest = sha256("".join(d.pop("id") for d in collected).encode()).hexdigest()
    verdict = out["limits"] and abs(exterior).max()<=8e-5 and all(d["ok"] for d in collected)
    from scripts.review_weaksolid30 import archive
    archive(dict(plan=PLAN,worker=m.sha(__file__),source=m.sha(grid),digest=digest,cases=collected,
                 uniform=low,exterior=exterior.tolist(),**out,passed=bool(verdict)),
            m.DOC/"guide-weak01.json.gz")


if __name__=="__main__":
    with p.model.session() as (_,s,_,_):
        study(s,sys.argv[1])
