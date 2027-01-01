"""Full-vector replay, signed 19 µm phase budgets and held-out transfers."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from scripts import gauss_circuit01 as gauss, circuit01 as y, review_conforming_rail as prior, review_bend01 as measured

b,c = y.b,y.c
OUT = y.PLAN.with_name("circuit01-conforming.json.gz")


def field(e,axes,args,index,i):
    """Check both Maxwell curls on clipped physical cells, without sparse matrices."""
    w,wave,pair,n,box,q = args
    y,z = axes
    m,h = len(y)-1,len(z)-1
    yc,zc = [(a[1:]+a[:-1])/2 for a in axes]
    dy,dz = np.diff(y)[:,None],np.diff(z)
    a,u,v = np.split(e,[(m-1)*(h-1),(2*m-1)*(h-1)])
    a,u,v = a.reshape(m-1,h-1),u.reshape(m,h-1),v.reshape(m-1,h)
    if min(dy.min(),dz.min())<=0 or not np.isfinite(e).all() or e.dtype!=np.float64:
        raise ValueError("Nonphysical field")
    omega = 2*np.pi/wave
    beta = omega*index
    A,U,V = np.pad(a,1),np.pad(u,((0,0),(1,1))),np.pad(v,((1,1),(0,0)))
    # Oriented H face integrals multiplied by omega, with axial samples in quadrature.
    x = np.diff(V,axis=0)*dz-np.diff(U)*dy
    t = (np.diff(A[1:-1])/dz-beta*v)*np.diff(yc)[:,None]*dz
    l = (beta*u-np.diff(A[:,1:-1],axis=0)/dy)*dy*np.diff(zc)
    second = (-np.diff(t/dz)+np.diff(l/dy,axis=0),
              np.diff(x/dz)+beta*l,-np.diff(x/dy,axis=0)-beta*t)
    flux = float(((u*l).sum()-(v*t).sum())/(2*omega))
    error,norm,component = 0.,0.,[]
    for f,action,j,k in zip((a,u,v),second,(yc,y,yc),(zc,zc,z),strict=True):
        area = np.outer(np.diff(j),np.diff(k))
        if w is None:
            core = area
        else:
            centres = (.312,-.312) if pair else (1.25,)
            core = np.outer(sum(prior.clip(j,d,w) for d in centres),prior.clip(k,q/48,.25))
        mass = 3.48**2*core+1.45**2*(area-core)
        error += ((action/omega**2-mass*f)**2/mass).sum()
        norm += (mass*f**2).sum()
        component.append((area*f**2).sum())
    residual = float(np.sqrt(error/norm))
    te = float(component[1]/sum(component[1:]))
    metrics = dict(residual=residual,flux=flux,te=te)
    ok = residual<=1e-8 and flux>0 and te>=.8 and 1.45<index<3.48
    if pair:
        p,d = [(u*np.outer(prior.clip(y,j,w),prior.clip(zc,q/48,.25))).sum() for j in centres]
        parity = abs(p-(-1)**i*d)/max(abs(p),abs(d))
        metrics["parity"] = float(parity)
        ok = ok and parity<=.06
    elif w is None:
        step = box[1]/(2*n)
        exact = np.sqrt(3.48**2-(wave/(2*box[1]))**2)
        fd = np.sqrt(3.48**2-(wave*np.sin(np.pi*step/(2*box[1]))/(np.pi*step))**2)
        metrics.update(discrete=abs(index-fd),continuum=abs(index-exact))
        ok = ok and abs(index-fd)<=1e-10 and abs(index-exact)<=1e-5
    else:
        single = prior.check(dict(y=y,z=z,E=e),(n,w,box,q,index/wave),1/wave)
        metrics.update({k:single[k] for k in ("Ey","asymmetry","exterior")})
        ok = ok and single["passed"]
    return bool(ok),metrics


def inspect(key,row,*,direct=False):
    args = row["args"]
    w,wave,pair,n,span,q = args
    indices = row["index"]
    if len(indices)!=1+pair or not np.isfinite(indices).all():
        raise ValueError("Missing index")
    ok = not pair or indices[0]>indices[1]
    if key[0]=="f":
        checks = []
        for value,(index,imag,te,power,parity) in zip(indices,row["modes"],strict=True):
            area = abs(row["area"]-(1+pair)*w*.25)
            valid = (value==index and area<=1e-12 and 1.45<index<3.48
                     and imag<=1e-8 and te>=.8 and power>0 and parity<=.06)
            checks.append((valid,dict(area=area,imag=imag,te=te,flux=power,parity=parity)))
    else:
        a,d,eps = y.geometry(w,pair,n,span,q)
        with np.load(y.ROOT/(key+".npz")) as raw:
            np.testing.assert_array_equal(raw["y"],a)
            np.testing.assert_array_equal(raw["z"],d)
            checks = []
            for i,(e,index) in enumerate(zip(raw["E"],indices,strict=True)):
                if direct:
                    e,error,delta = gauss.reconstruct(a,d,eps,e,2*np.pi*index/wave)
                valid,values = field(e,(a,d),args,index,i)
                if direct:
                    values.update(agreement=error,change=delta)
                    valid = valid and error<=1e-10
                checks.append((valid,values))
    return ok and all(v for v,_ in checks),[z for _,z in checks]


def observables(a):
    lead,plus,minus = a.T
    return np.stack([lead,plus,minus,plus-minus,plus-lead,minus-lead])


def score(grid,fem,w,wave,fixed):
    spread = np.ptp(fem,axis=0)
    a = observables(grid)
    r = observables(fem)[...,-1]
    curves = defaultdict(list)
    for i,values in enumerate(a):
        for name,signed in prior.phases(values,r[i],wave).items():
            curves[name].append(signed)
    if (w,wave) in fixed:
        curves["fixed_k"].append((2*np.pi*19/wave*(a[0]-fixed[w,wave])).tolist())
    # Independent count from the shaped tensor, including signed interval order.
    p = 2*np.pi*19/wave
    expected = a.reshape(6,3,2,4)
    tests = dict(FEM=p*(a-r[:,None]),mesh=p*np.diff(expected,axis=1),box=p*np.diff(expected,axis=2),
                 span=p*np.ptp(expected,axis=3),quarters=p*(expected[...,3]-expected[...,1]))
    for key,v in tests.items():
        np.testing.assert_allclose(np.asarray(curves[key]).ravel(),v.ravel(),atol=1e-12,rtol=0)
    return curves,spread


def collect():
    if c.sha(gauss.PLAN)!=gauss.PIN:
        raise ValueError("Recovery plan")
    old = b.r.packet("circuit-rail-conforming")
    if not old["passed"]:
        raise ValueError("Initial conforming reference")
    fixed = {(v["width"],v["wave"]):np.asarray(v["indices"]) for v in old["bands"]}
    raw = defaultdict(list)
    checks = {"y":defaultdict(list),"f":defaultdict(list)}
    hashes,fail,peak,seconds = [],[],0,0.
    second,recovered = [],defaultdict(list)
    for kind,group in y.cases().items():
        for i,args in enumerate(group):
            key = f"{kind}{i}"
            row = y.stage(key,args)
            ok,data = inspect(key,row)
            if not ok:
                fail.append(key)
            if kind=="y":
                valid,fields = inspect(key,row,direct=True)
                if not valid:
                    second.append(key)
                for entry in fields:
                    for name,z in entry.items():
                        recovered[name].append(z)
            elif not ok:
                second.append(key)
            for entry in data:
                for name,z in entry.items():
                    checks[kind][name].append(z)
            hashes.append(row["sha"])
            peak = max(peak,row["peak"])
            seconds += row["seconds"]
            w,wave,pair,*_ = args
            if w is not None:
                raw[kind,w,wave,pair].append(row["index"])
    tests,spreads,bands = defaultdict(list),[],[]
    for kind,w,wave,pair in raw:
        if kind!="y" or pair:
            continue
        grid,fem = (np.concatenate([raw[t,w,wave,p] for p in (False,True)],axis=1) for t in ("y","f"))
        curves,spread = score(grid,fem,w,wave,fixed)
        spreads.extend(spread)
        for k,v in curves.items():
            tests[k].extend(v)
        bands.append(dict(width=w,wave=wave,yee=grid.tolist(),fem=fem.tolist()))
    count = {k:measured.old.summary(np.asarray(t)) for k,t in tests.items()}
    phase = max(spreads)<=.0005 and all(not v[2] for v in count.values())
    ok = not fail and phase
    extra = dict(plan=gauss.PIN,worker=c.sha(Path(gauss.__file__)),failed=second,
                 limits=prior.bounds(recovered),passed=bool(not second and phase))
    return dict(plan=y.PIN,worker=c.sha(Path(y.__file__)),review=c.sha(Path(__file__)),
                archive=sha256("".join(hashes).encode()).hexdigest(),stages=len(hashes),seconds=seconds,peak=peak,
                limits={k:prior.bounds(v) for k,v in checks.items()},failed=fail,passed=bool(ok),
                spread=max(spreads),tests=count,bands=bands,gauss=extra)


def rates(data,width,tag):
    # The last Yee block is the largest box at 72 layers. Its first row has q=0.
    values = [row for row in data["bands"] if row["width"]==width]
    wave = np.array([row["wave"] for row in values])
    index = np.stack([row[tag][-4 if tag=="yee" else -1] for row in values])
    return 2*np.pi*index/wave[:,None]


def compare(data):
    report = b.r.packet("circuit01")
    if report["prediction"]!=c.sha(b.FORECAST) or b.prediction()!=b.FORECAST.read_bytes():
        raise ValueError("Original forecast")
    scores,corner = {},{}
    for tag in ("yee","fem"):
        power = []
        for width in y.WIDTHS:
            rate = rates(data,width,tag)
            power.append(float(np.sin(2*(rate[1,1]-rate[1,2]))**2))
        corner[tag] = power
        beta = rates(data,.5,tag)
        entries = {}
        for name,row in report["rows"].items():
            m,L = map(int,name.split("-"))
            col = b.rates(m)[0]
            out = b.r.column(row["s"])
            pred = b.transfer(col[:,:2],2*(L-2)*(beta[:,1:]-beta[:,:1]))[0]
            a,d = measured.parity(pred),measured.parity(out)
            ok = bool(np.min(abs(np.stack([a,d]))**2)>.02)
            entries[name] = [measured.compare(pred,out[:,:2]),ok,measured.old.summary(np.angle(a/d))]
        scores[tag] = entries
    corner["pass"] = bool(np.max(abs(np.diff(list(corner.values()),axis=0)))<=.035)
    return dict(measurements=c.sha(measured.OUT),transfers=scores,power=corner)


if __name__=="__main__":
    d = collect()
    if sys.argv[1:]!=["rates"]:
        d.update(compare(d))
        data = b.r.b.encoded(d)
        if sys.argv[1:]==["write"]:
            with OUT.open("xb") as f:
                f.write(data)
        if OUT.read_bytes()!=data:
            raise ValueError("Control receipt")
    print(d["passed"],d["spread"],d["tests"],d["failed"],d["gauss"])
