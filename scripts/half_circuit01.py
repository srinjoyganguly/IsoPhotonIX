"""Acquire one isolated half-coupler or an independent two-straight control."""
import gzip
from hashlib import sha256
import os
from pathlib import Path
import resource
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scripts import clock16_bend01 as timer, review_bend01 as prior

b,c = timer.b,timer.c
PLAN = b.PLAN.with_name("circuit01-half.txt")
PIN = "486b4739cbbb7d47f11f3f594995cd0d8cfd285916791071578991684f56a23a"
ROOT = b.ROOT/"half"
CASES = ("S","1","3","2")


def straight(v,x,y,z,control):
    """Copy the complete central plane, at +dx/2 when there is no x=0."""
    src = np.flatnonzero(x>=0)[0]
    mid = v[src]
    if abs(x[src])>.032:
        raise ValueError("Expected central plane")
    a,d = abs(abs(y[:,None])-1.25),abs(z)
    np.testing.assert_allclose(mid[(a<=.15)&(d<.05)],1/3.48**2,atol=5e-7,rtol=0)
    np.testing.assert_allclose(mid[(a>=.4)|(d>.21)],1/1.45**2,atol=5e-7,rtol=0)
    move = (abs(x)<9.5)&((x<0)|control)
    result = v.copy()
    result[move] = mid
    np.testing.assert_array_equal(result[~move],v[~move])
    return result


def tensor(m,case,source,meta,out):
    import h5py
    with gzip.open(source) as g,out.open("xb") as f:
        shutil.copyfileobj(g,f)
    if c.sha(out)!=meta["file"]:
        raise ValueError("Tensor source")
    shape = (22*m-1,11*m//2-1,5*m//4+1)
    with h5py.File(out,"r+") as h:
        a = h["chi1inv"][:]
        if sha256(a).hexdigest()!=meta["active"]:
            raise ValueError("Input")
        entries = []
        for (j,d),sl in c.parent.w.blocks(h["num_chi1inv"][:],len(a)):
            if sl.stop-sl.start!=np.prod(shape):
                continue
            if (j,d) not in ((0,0),(1,1),(4,2)):
                if np.any(a[sl]):
                    raise ValueError("Nonzero cross tensor")
                continue
            j,d = int(j),int(d)
            v = a[sl].reshape(shape)
            axes = [(2*np.arange(n)+start+int(i==d))/(2*m)
                    for i,(n,start) in enumerate(zip(shape,(-22*m+2,-11*m//2+2,-2)))]
            probe, = [p for p in meta["checks"] if p[0]==j and p[1]==d]
            ix = tuple(np.flatnonzero(abs(x-y)<1e-14).item() for x,y in zip(axes,probe[2]))
            if v[ix]!=probe[-1]:
                raise ValueError("Coordinates")
            if case in ("1","3"):
                v[:] = timer.splice.slide(v,axes[0],m,int(case))
            entries.append((j,d,axes,v))
        original = sha256(a).hexdigest()
        if case in ("1","3"):
            p = b.ROOT/f"exact/{m}-{case}/stage.json"
            row = b.r.packet("circuit01")["rows"][f"{m}-{case}"]
            if c.sha(p)!=row["stage"][0] or original!=c.read(p)["key"]["active"]:
                raise ValueError("Changed parent")
        checks = []
        for j,d,axes,v in entries:
            new = straight(v,*axes,case=="S")
            i = np.unravel_index(np.argmax(abs(new-v)),shape)
            if abs(new[i]-v[i])<.1:
                raise ValueError("No bend removed")
            checks.append([j,d,[float(x[k]) for x,k in zip(axes,i)],float(new[i])])
            v[:] = new
        if len(checks)!=3 or not np.isfinite(a).all():
            raise ValueError("Imported tensor")
        h["chi1inv"][:] = a
        return checks,original,sha256(a).hexdigest()


def build(mp,m,case):
    if (m not in (16,20,24) or case not in CASES or c.sha(PLAN)!=PIN
            or b.prediction()!=b.FORECAST.read_bytes()):
        raise ValueError("Half-coupler protocol")
    model,ref,path,info,_ = b.sources(m)
    folder = ROOT/f"{m}-{case}"
    folder.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=folder) as tmp:
        checks,old,new = tensor(m,case,path,info,Path(tmp)/"structure.h5")
        class Restored:
            def __getattr__(self,name):
                return getattr(mp,name)
            def Simulation(self,**kwargs):
                kwargs["geometry"] = []
                s = mp.Simulation(**kwargs)
                s.load(tmp,load_fields=False)
                return s
        s,mon = c.native.build_simulation(Restored(),model,3,m,False)
        b.r.d.verify(s,Path(tmp),checks,mp)
    for i in (0,1):
        v = mp.FluxRegion(center=mp.Vector3(0,model["ports"][i]["y"]),
                          direction=mp.X,size=mp.Vector3(0,*model["aperture"]))
        mon[4+i] = s.add_flux(1/1.55,.04,3,v,decimation_factor=1)
    key = dict(c.key(mp,24),plan=PIN,case=case,mesh=m,worker=c.sha(Path(__file__)),original=old,active=new,
               guard=c.sha(Path(timer.guard.__file__)),timer=timer.identity(),reference=c.sha(ref))
    return s,mon,model,ref,folder,key


def project(mp,s,mon,model,ref,folder,m):
    def signed(i,direction):
        port = dict(model["ports"][i%4])
        if i>3:
            port["x"] = 0.
        np.testing.assert_allclose(mp.get_flux_freqs(mon[i]),model["frequency_per_um"],rtol=0,atol=2e-15)
        amp,index,_,_ = c.native.project(mp,s,mon[i],port,model,direction,m)
        v = s.get_flux_data(mon[i])
        flux = b.r.signed(v.E,v.H)
        np.testing.assert_allclose(flux,mp.get_fluxes(mon[i]),atol=1e-11,rtol=0)
        return amp,flux*direction,np.abs(index)
    inc = b.incident(ref,m)
    s.load_flux_data(mon[3],inc)
    amp,power,index = signed(3,-1)
    if min(power)<=0 or min(abs(amp)**2)<max(abs(amp)**2)*1e-6:
        raise ValueError("Weak reference")
    envelope = np.stack([v.reshape(-1,3) for v in (inc.E,inc.H)])
    with np.load(folder/"fields.npz") as raw:
        if len(raw.files)!=12 or not all(np.isfinite(v).all() for v in raw.values()):
            raise ValueError("Raw arrays")
        c.restore(s,mon,raw)
        flux = np.stack([prior.mutual.project(np.stack([raw[k+str(i)].reshape(-1,3)
                         for k in "EH"]),envelope)[0] for i in (0,1,4,5)],axis=1)
    out,f,n = map(np.array,zip(*(signed(i,-model["ports"][i%4]["inward_sign"]) for i in range(6))))
    col = (out/amp).T
    return dict(s=prior.pairs(col),aperture=(f/power).T.tolist(),mutual=prior.pairs(flux),
                overlap=prior.compare(col[:,[0,1,4,5]],flux),indices=n.T.tolist(),incident=index.tolist())


def run(m,case,action):
    if action not in ("acquire","check"):
        raise ValueError("Mode")
    mp = c.solver()
    mp.verbosity(0)
    s,mon,cfg,ref,folder,key = build(mp,m,case)
    raw,p = folder/"fields.npz",folder/"stage.json"
    if action=="acquire" and not p.exists():
        s.load_minus_flux_data(mon[3],b.incident(ref,m))
        guard = timer.guard.Guard(mp,s,mon,folder,folder,dict(key,earlier=None))
        stage = timer.clock(mp,guard,mon,folder,key)
        c.native.atomic_archive(raw,**c.data(s,mon))
        c.native.atomic_json(p,dict(key=key,stage=stage,raw=c.sha(raw),cpu=sorted(os.sched_getaffinity(0)),
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    receipt = b.r.stage(folder,key)
    bound = timer.guard.check(folder,dict(key,earlier=None))
    row = dict(receipt=receipt[0],stage=receipt[1:],clock=c.sha(folder/"ports.json"),raw=c.sha(raw),
               limit=bound,key=key,**project(mp,s,mon,cfg,ref,folder,m))
    s.reset_meep()
    path = folder/"review.json"
    if action=="acquire" and not path.exists():
        c.native.atomic_json(path,row)
    if c.read(path)!=row:
        raise ValueError("Changed field review")
    print(c.sha(path),row["stage"],row["overlap"],flush=True)


if __name__=="__main__":
    mesh,case,mode = sys.argv[1:]
    run(int(mesh),case,mode)
