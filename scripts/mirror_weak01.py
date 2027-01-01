"""Reconstruct native flux on a symmetry-reduced integration volume."""
import gzip
import json
import sys

import numpy as np
from scripts import flux_weak01 as f

PLAN = "eaffcc839a9f84ad9979375d4e6265dc546b53610e859537b16313dfbfc0612b"


def weights(r):
    if r%2 or r<2:
        raise ValueError("Half-cell mirrors")
    h = 5*r//2
    v = np.r_[np.zeros(h),.875,.125,np.ones(h-2),.875,.125]
    return 4*np.outer(v,v)/r**2


def line(o,d,n):
    if n<2:
        raise ValueError("Unregistered partition")
    z = np.ones(n)
    z[:2] = o.s0.in_direction(d),o.s1.in_direction(d)
    if n<=3 and z[-2]!=o.e1.in_direction(d):
        raise ValueError("Quadrature at shared edge")
    z[-2:] = o.e1.in_direction(d),o.e0.in_direction(d)
    return z


def static(mp,r):
    from measure_vector_step_meep import FREQ,CLAD
    source = mp.Source(mp.GaussianSource(FREQ,fwidth=.22,cutoff=3.5),center=mp.Vector3(-1.875,.375,.375),
                       component=mp.Ey)
    sim = mp.Simulation(cell_size=mp.Vector3(6,6,6),resolution=r,Courant=.5,k_point=mp.Vector3(),
        default_material=mp.Medium(epsilon=CLAD),sources=[source],
        symmetries=[mp.Mirror(mp.Y),mp.Mirror(mp.Z)],
        boundary_layers=[mp.PML(h,direction=d) for h,d in zip((.625,.5,.5),(mp.X,mp.Y,mp.Z))])
    ax = (-1.25,1.25)
    monitors = [sim.add_flux(FREQ,0,1,mp.FluxRegion(center=mp.Vector3(x),size=mp.Vector3(0,5,5),
                                                   direction=mp.X),decimation_factor=1) for x in ax]
    predicted = weights(r)
    area = predicted.sum()
    error,chunks = 0.,0
    try:
        sim.run(until=.2)
        for x,mon in zip(ax,monitors):
            e,h = mon.E,mon.H
            data = {c:np.zeros((2,*predicted.shape)) for c in (mp.Ey,mp.Ez)}
            while e or h:
                j,sign = {mp.Ey:(mp.Hz,1),mp.Ez:(mp.Hy,-1)}[e.c]
                if (h.c!=j or not e.include_dV_and_interp_weights or h.include_dV_and_interp_weights or
                    e.stored_weight*h.stored_weight.conjugate()!=4*sign or e.sn!=h.sn or e.N!=h.N):
                    raise ValueError(("Native components",e.c,h.c,e.sn,h.sn,e.stored_weight,h.stored_weight))
                lines,slices = [],[]
                for d in (mp.X,mp.Y,mp.Z):
                    lo,hi = e._is.in_direction(d),e.ie.in_direction(d)
                    if lo!=h._is.in_direction(d) or hi!=h.ie.in_direction(d):
                        raise ValueError("Native support")
                    a = line(e,d,1+(hi-lo)//2)
                    np.testing.assert_array_equal(a,line(h,d,len(a)))
                    offset = int(1-2*x*r) if d==mp.X else 5*r+1
                    lines.append(a)
                    slices.append(slice((lo+offset)//2,1+(hi+offset)//2))
                a,b,c = lines
                if a.size*b.size*c.size!=e.N or e.dV1!=0:
                    raise ValueError("Native grid")
                data[e.c][tuple(slices)] += 4*e.dV0*a[:,None,None]*np.outer(b,c)
                chunks += 1
                e,h = e.next_in_dft,h.next_in_dft
            error = max(error,*(np.max(abs(q-.5*predicted))*r**2 for q in data.values()))
    finally:
        sim.reset_meep()
    return dict(r=r,count=chunks,area=area,error=error,ok=bool(abs(area-25)<=1e-12 and error<=1e-12))


def asymmetry(a):
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or len(a)%2:
        raise ValueError("Expect square plane")
    m = len(a)//2
    peak = abs(a).max()
    if not peak>0:
        raise ValueError("Empty signal")
    result = []
    for k in (0,1):
        b = abs(a-np.flip(a,k))/peak
        result.append([b.max(),np.delete(b,[m-1,m],axis=k).max()])
    return np.array(result)


def measure(root,r):
    with np.load(root/"box.dat") as data:
        net,center = data["flux"],data["waves"]
    w = weights(r)
    out = []
    for i in range(2):
        with np.load(root/f"face-{i}.npz") as data:
            old = []
            inside = []
            for j in (0,1):
                x = np.array([[data[f"{j}-{t}-{a}"] for a in range(4)] for t in (-1,1)])
                old.append(f.paired(x,center[i,j],w,net[i,j]))
                for a,b,c,d in x:
                    inside.append(asymmetry((a*d.conj()-b*c.conj()).real))
        error = abs(np.array(old)[:,:2]).max(axis=0)
        delta = old[1][2]/old[0][2]-net[i,1]/net[i,0]
        mirror = np.max(inside,axis=0)
        ok = max(*error,abs(delta),mirror[:,1].max())<=1e-8
        out.append(dict(field=error[0],power=error[1],ratio=delta,mirror=mirror.tolist(),passed=bool(ok)))
    return out


def study(mp,s,cmd):
    m = s.m
    plan = m.DOC/"mirror-weak01.json"
    if (m.sha(plan)!=PLAN or m.read(plan)["flux"]!=m.sha(f.__file__) or
        m.read(plan)["protocol"]!=m.sha(m.DOC/"flux-weak01.json")):
        raise ValueError("Protocol")
    if cmd in ("8","32","40"):
        print(static(mp,int(cmd)))
        return
    if cmd!="review":
        raise ValueError("Command")
    controls = [static(mp,r) for r in (8,*s.R)]
    if not all(t["ok"] for t in controls):
        raise ValueError(controls)
    previous = m.DOC/"flux-weak01.json.gz"
    original = json.loads(gzip.decompress(previous.read_bytes()))
    scores = []
    for r in s.R:
        for a,b in s.PAIRS:
            root = s.stage(r)/s.tag(a,b)
            k = len(scores)
            old = original["samples"][k:k+2]
            if f.score(m,r,m.read(root/"faces.json"),root)!=old:
                raise ValueError("Paired fields")
            if m.sha(root/"box.dat")!=m.read(root/"solid.json")["fields"]:
                raise ValueError("Native flux")
            scores.extend(measure(root,r))
    from scripts.review_weaksolid30 import archive
    archive(dict(worker=m.sha(__file__),plan=PLAN,source=m.sha(previous),static=controls,epochs=scores,
                 pilot=all(q["passed"] for q in scores[:2]),others=all(q["passed"] for q in scores[2:])),
            m.DOC/"mirror-weak01.json.gz")


if __name__=="__main__":
    with f.model.session() as (mp,s,_,_):
        study(mp,s,sys.argv[1])
