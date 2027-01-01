"""Polarise the signed native detectors in the source-free clearance experiments."""
from pathlib import Path
import json
import shutil
import sys

import numpy as np

from scripts import review_clearance_mat01 as q

c, f = q.c, q.f
PLAN = c.PLAN.with_name("native-mat01-plan.json")
PIN = "65e768519668bea7ecac40573b02eb5411624548ae3cb76e060f2ea0eee59a91"
T = (np.array([80,90,100])[:,None]+np.arange(4)*.375).ravel()
W = np.arange(len(T))*(-1.)**np.arange(len(T))/16


def stamp(r,case):
    spec = json.loads(PLAN.read_bytes())
    if (f.sha(PLAN)!=PIN or f.sha(c.__file__)!=spec["worker"] or f.sha(q.__file__)!=spec["review"]
            or spec["previous"]!=c.PIN or r not in (8,24,32) or case not in c.a.RING):
        raise ValueError("Unregistered problem")
    return dict(plan=PIN,worker=f.sha(__file__),parent=c.stamp(case=="loaded",r))


def matrix(points,sums,held):
    n = len(T)
    i,j = np.triu_indices(n,1)
    if points.shape!=(n,46) or sums.shape!=(len(i),46) or held.shape!=(46,):
        raise ValueError("Observation shape")
    rows = np.vstack((points,sums,held))
    error = max(c.validate(rows))
    np.testing.assert_array_equal(points[:,0],T)
    b = points[:,4:]
    g = np.zeros((n,n,b.shape[1]))
    g[np.arange(n),np.arange(n)] = b
    g[i,j] = g[j,i] = (sums[:,4:]-b[i]-b[j])/2
    ev = np.linalg.eigvalsh(g[:,:,[0,9]].transpose(2,0,1))
    y = points[:,1:4]
    z = np.vstack((y[i]+y[j],W@y))
    u = np.r_[W@y,np.einsum("i,j,ijk->k",W,W,g)]
    def relative(a,b):
        return np.linalg.norm(a-b)/np.linalg.norm(b)
    terms = [error,max(-ev[:,0]/ev[:,-1]),relative(z[:-1],sums[:,1:4]),
             relative(u[:3],held[1:4]),relative(u[3:],held[4:])]
    if not np.all(np.array(terms)<=1e-10):
        raise ArithmeticError(terms)
    return g,terms


def superpose(r,bus,files,target,weights):
    from contextlib import ExitStack
    import h5py
    with ExitStack() as stack:
        z = stack.enter_context(h5py.File(target,"r+"))
        inputs = [stack.enter_context(h5py.File(p)) for p in files]
        for k,v in z.items():
            if not v.size or k=="t":
                continue
            if k.startswith("num_f"):
                for x in inputs:
                    np.testing.assert_array_equal(x[k][:],v[:])
                continue
            if k not in ("f","f_w","f_u") or v.dtype!="float64":
                raise ValueError("Unexpected field")
            for j in range(0,len(v),500000):
                span = slice(j,j+500000)
                v[span] = sum(w*x[k][span] for x,w in zip(inputs,weights,strict=True))
    # Repeated loads into one object change the outer PML-face observations.
    # Always use a new simulation. The independent signed check includes these faces.
    sim = c.build(r,bus)
    sim.load_fields(str(target))
    if sim.meep_time()!=160+T[0] or sim.fields.last_source_time()>160:
        raise ArithmeticError("Active or mismatched clock")
    values = c.sample(sim)
    sim.reset_meep()
    return values


def acquire(root,d,r,case):
    f.preflight()
    meta = stamp(r,case)
    path = d/f"r{r}-{case}"
    path.mkdir()
    bus = case=="loaded"
    if r>8:
        meta["controls"] = [read(d,8,name)[3] for name in c.a.RING]
        old,meta["run"],_ = q.read(root,r,case)
        start, = (root/path.name).glob(f"{480*r}-*/state.json")
        meta["checkpoint"] = f.sha(start)
    sim = c.build(r,bus)
    if r>8:
        info = dict(meta["parent"],pilots=c.verified(root))
        f.restore(start.parent,sim,info)
    files,points = [],[]
    for j,t in enumerate(T):
        step = int((160+t)*2*r)
        while sim.timestep()<step:
            sim.fields.step()
        row = c.sample(sim)
        if r>8:
            np.testing.assert_array_equal(row,old[int(8*t)])
        points.append(row)
        name = path/f"state{j}.h5"
        sim.dump_fields(str(name))
        files.append(name)
    sim.reset_meep()
    target = path/"sum.h5"
    shutil.copyfile(files[0],target)
    pair = [superpose(r,bus,[files[i],files[j]],target,(1,1)) for i,j in zip(*np.triu_indices(len(T),1))]
    held = superpose(r,bus,files,target,W)
    packet = dict(points=np.array(points),sums=np.array(pair),held=np.array(held))
    meta["data"] = c.a.save(path/"pairs.npz",**packet)
    meta["states"] = [f.sha(p) for p in files+[target]]
    _,meta["checks"] = matrix(**packet)
    f.write(path/"run.json",meta)


def read(d,r,case):
    path = d/f"r{r}-{case}"
    header = path/"run.json"
    meta = json.loads(header.read_bytes())
    spec = dict(stamp(r,case),data=f.sha(path/"pairs.npz"))
    if r>8:
        spec["controls"] = [read(d,8,name)[3] for name in c.a.RING]
    if any(meta[k]!=v for k,v in spec.items()):
        raise ValueError("Native observation changed")
    with np.load(path/"pairs.npz") as z:
        g,checks = matrix(**z)
        np.testing.assert_allclose(checks,meta["checks"],atol=1e-13,rtol=0)
        return g,z["points"],meta,f.sha(header)


if __name__=="__main__":
    acquire(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
