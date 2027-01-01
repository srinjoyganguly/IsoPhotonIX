"""Native, paired-centre and staggered power on the same Meep fields."""
import gzip
from itertools import product
import json
import sys
from unittest.mock import patch

import numpy as np
from scripts import map_weak01 as model, phase_weak01 as phase

PLAN = "3c2ece3e31c28262f32b6e6da5606a0fcc45f28f11d90e1d055bd8428c181ce1"
SIGNS = (-1,1,-1,1,-1,1)


def staggered(arrays,counts,d,r):
    """Return flux along +d, excluding sites outside the integration box."""
    def power(e,h,j):
        def line(k):
            n = counts[k]
            # The finite volume includes both boundary nodes with weight 1/2.
            if k==j:
                return np.r_[0.,np.ones(n),0.]
            return np.r_[.5,np.ones(n-1),.5]
        w = np.outer(*(line(i) for i in range(3) if i!=d))
        if h.shape!=w.shape or e.shape!=w.shape:
            raise ValueError("Unregistered Yee grid")
        return np.sum(w*(e*h.conj()).real)/r**2
    a,b,c,e = arrays
    return power(a,e,(d+1)%3)-power(b,c,(d+2)%3)


def paired(fields,center,w,native):
    """Power interpolation and field interpolation are different operations."""
    if fields.shape!=(2,*center.shape) or center.shape!=(4,*w.shape) or native<=0:
        raise ValueError("Axial samples")
    def p(a,b,c,d):
        return np.sum(w*(a*d.conj()-b*c.conj()).real)
    estimate = .5*(p(*fields[0])+p(*fields[1]))
    err = np.linalg.norm(fields.mean(axis=0)-center)/np.linalg.norm(center)
    return err,estimate/native-1,estimate


def controls(s,create=False):
    """Check registered site, straight and aperture controls before any drive."""
    m = s.m
    sites = model.verify(s)
    s.admit()
    data = json.loads(gzip.decompress((m.DOC/"vector-eme-weakgrid30.json.gz").read_bytes()))
    refs = np.array(data["levels"][-1]["beta"][0])/model.g.K
    rows = []
    for r,w in product(s.R,s.W):
        a,b = [phase.predict(s,r,w,L) for L in (8,10)]
        path = s.stage(r)/"probes"/f"w{w}-r{r}-span6.0"/"receipt.json"
        native = m.read(path)["candidates"]
        rows.append(dict(mesh=r,width=w,small=a,large=b,aperture=b["n"]-a["n"],
                         modes=native,admitted=s.z.admitted(path)))
    index = np.array([row["large"]["n"] for row in rows]).reshape(2,2)
    changes = np.diff(index,axis=0)[0]
    good = all(row["small"]["ok"] and row["large"]["ok"] and abs(row["aperture"])<=8e-5
               and row["admitted"]==[1] for row in rows)
    converged = bool(np.all(abs(index-refs)<=8e-5) and max(abs(changes))<=8e-5)
    report = dict(map=model.PLAN,plan=PLAN,worker=m.sha(__file__),sites=sites,
                  masks=m.sha(s.MASK),cuts=m.read(s.MASK)["check"],rows=rows,
                  errors=(index-refs).tolist(),changes=changes.tolist(),controls=good,converged=converged)
    p = m.DOC/"map-weak01.json.gz"
    if create:
        from scripts.review_weaksolid30 import archive
        archive(report,p)
    if report!=json.loads(gzip.decompress(p.read_bytes())) or not good:
        raise ValueError("Map or port controls")
    return report


def monitors(mp,sim):
    from measure_vector_step_meep import FREQ
    e,h = (mp.Ex,mp.Ey,mp.Ez),(mp.Hx,mp.Hy,mp.Hz)
    for i,sign in enumerate(SIGNS):
        d = i//2
        u,v = (d+1)%3,(d+2)%3
        cs = [e[u],e[v],h[u],h[v]]
        size = [2.5,5.,5.]
        x = sign*size[d]/2
        size[d] = 0
        for j in ((0,-1,1) if d==0 else (0,)):
            c = [0.,0.,0.]
            c[d] = x+j/(2*sim.resolution)
            obj = sim.add_dft_fields(cs,[FREQ],center=mp.Vector3(*c),size=mp.Vector3(*size),
                                     yee_grid=j==0,decimation_factor=1)
            yield f"{i}-{j}",obj,cs


def snapshot(m,sim,extra,folder,key,i):
    rows = {}
    for name,monitor,cs in extra:
        if monitor.chunks.get_decimation_factor()!=1:
            raise ValueError("Sample stride")
        for j,c in enumerate(cs):
            rows[f"{name}-{j}"] = sim.get_dft_array(monitor,c,0).squeeze()
    marker,raw = [folder/f"face-{i}.{tag}" for tag in ("json","npz")]
    if not marker.exists():
        with raw.open("xb") as f:
            np.savez_compressed(f,**rows)
        m.save(marker,dict(key=key,step=sim.timestep(),data=m.sha(raw)))
    if m.read(marker)!=dict(key=key,step=sim.timestep(),data=m.sha(raw)):
        raise ValueError("Epoch metadata")
    with np.load(raw) as f:
        for name,a in rows.items():
            np.testing.assert_array_equal(f[name],a)


def score(m,r,key,folder):
    first,last = {32:(4277,6197),40:(5346,7746)}[r]
    with np.load(folder/"box.dat") as f:
        flux,center = f["flux"],f["waves"]
    with np.load(folder/"aperture-5.npz") as f:
        w = f["weights"]
    details = []
    for i,step in enumerate((first,last)):
        marker,raw = [folder/f"face-{i}.{tag}" for tag in ("json","npz")]
        if m.read(marker)!=dict(key=key,step=step,data=m.sha(raw)):
            raise ValueError("Epoch identity")
        with np.load(raw) as f:
            def get(j,k):
                return [f[f"{j}-{k}-{a}"] for a in range(4)]
            counts = [5*r//2,5*r,5*r]
            net = np.array([s*staggered(get(j,0),counts,j//2,r) for j,s in enumerate(SIGNS)])
            check = [paired(np.array([get(j,-1),get(j,1)]),center[i,j],w,flux[i,j]) for j in (0,1)]
        delta = check[1][2]/check[0][2]-flux[i,1]/flux[i,0]
        e = np.max(abs(np.array(check)[:,:2]),axis=0)
        if not net[0]<0 or not np.isfinite(net).all():
            raise ValueError("Invalid net input")
        net /= -net[0]
        mirror = max(abs(net[2::2]-net[3::2]))
        details.append(dict(id=m.sha(marker),field=e[0],power=e[1],ratio=delta,
            flux=net.tolist(),closure=net.sum(),mirror=mirror,
            paired=bool(max(*e,abs(delta))<=1e-8),
            closed=bool(abs(net.sum())<=.0002 and mirror<=1e-8)))
    return details


def drive(mp,s,material,r,a,b,mode):
    m = s.m
    folder = s.stage(r)/s.tag(a,b)
    extra,epochs = [],[]
    key = dict(worker=m.sha(__file__),plan=PLAN,r=r,a=a,b=b,ports=m.sha(m.DOC/"map-weak01.json.gz"))
    run = folder/"faces.json"
    if mode=="new" and not run.exists():
        folder.mkdir(exist_ok=True)
        m.save(run,key)
    if m.read(run)!=key:
        raise ValueError("Drive identity")

    class Capture(mp.Simulation):
        def init_sim(self,*args,**kw):
            if not extra:
                extra.extend(monitors(mp,self))
            return super().init_sim(*args,**kw)

        def run(self,*args,**kw):
            super().run(*args,**kw)
            snapshot(m,self,extra,folder,key,len(epochs))
            epochs.append(self.timestep())
    with material(r),patch.object(mp,"Simulation",Capture):
        old = s.drive(r,a,b,mode)
    return old,score(m,r,key,folder)


def main():
    from scripts import review_weaksolid30 as review
    with model.session() as (mp,s,material,_):
        m = s.m
        plan = m.DOC/"flux-weak01.json"
        if m.sha(plan)!=PLAN or any(m.sha(k)!=v for k,v in m.read(plan)["pins"].items()):
            raise ValueError("Protocol")
        cmd,*args = sys.argv[1:]
        cfg = controls(s,cmd=="controls")
        if cmd=="review":
            cases,details = [],[]
            for r in s.R:
                baseline = []
                for a,b in s.PAIRS:
                    old,scores = drive(mp,s,material,r,a,b,"verify")
                    details.extend(scores)
                    baseline.append(old)
                cases.append((r,s.stage(r),baseline))
            out = review.compare(dict(plan=PLAN,worker=m.sha(__file__)),cases)
            ok = all(v["paired"] and v["closed"] for v in details)
            out.update(samples=details,readouts=ok,
                       joint=bool(ok and out["passed"] and cfg["converged"]))
            review.archive(out,m.DOC/"flux-weak01.json.gz")
        elif cmd!="controls":
            r,a,b = map(int,args)
            if cmd not in ("new","resume","verify") or r not in s.R or (a,b) not in s.PAIRS:
                raise ValueError("Drive")
            print(drive(mp,s,material,r,a,b,cmd))


if __name__=="__main__":
    main()
