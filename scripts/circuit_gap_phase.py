"""Isolate the two uniform gaps in the archived FDTDX–Meep phase discrepancy."""
import argparse
import gzip
import json
import os
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import scipy
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh

from scripts import calibrate_fdtdx_multiport as fd
from scripts.measure_short_coupler import digest
from scripts.phase_polygon_material import extruded_yee
from scripts.predict_short_coupler import encoded, invert
from scripts.propagate_rail import operator

DOC=Path("docs/verification")
PLAN=DOC/"circuit-gap-phase-protocol.json"


def slices(m):
    model=json.loads(Path("examples/hierarchical-coupler/direct-em.json").read_bytes())["study"]["model"]
    shape,_,axes,ports=fd.grid(model,m)
    root=Path("datasets/hierarchy-fdtdx"+("-fine" if m==20 else ""))
    proof=json.loads((root/"cpu-modes.json").read_bytes())
    mask=extruded_yee(model,m,axes,model["polygons"])
    if fd.digest(mask)!=proof["full_tensor_sha256"]:
        raise ValueError("Archived mask tensor mismatch")
    left=shape[0]//2-round(4.75*m)
    pair=mask[:,left].copy()
    np.testing.assert_array_equal(pair,mask[:,shape[0]-left])
    i,y,z=ports[1]["start"]
    _,w,h=ports[1]["shape"]
    single=extruded_yee(model,m,axes,[fd.straight_polygon(model,1)])[:,i].copy()
    if fd.digest(single[:,y:y+w,z:z+h])!=proof["ports"][1]["tensor_sha256"]:
        raise ValueError("Archived straight cross-section mismatch")
    return single,pair


def cell(m,tensor,k,kind,wave):
    ny,nz=tensor.shape[1:]
    dt=.99/(np.sqrt(3)*m)
    b=m*np.sin(np.pi*k/m)/np.pi
    y,z=[np.arange(n+1)/m for n in (ny,nz)]
    c,mass,length=operator(y,z,np.ones((ny,nz)),b)
    ex,ey,ez=1/(1/tensor).astype(float)
    mass*=np.concatenate([a.ravel() for a in (ex[1:,1:],ey[:,1:],ez[1:,:])])
    d=diags(np.sqrt(length))@c@diags(1/np.sqrt(mass))
    a=(d.T@d).tocsc()
    # The PEC TE01 control uses one half sine wave along z.
    exact=(np.hypot(2*np.pi*b,2*m*np.sin(np.pi/(2*nz)))/3.48)**2
    shift=exact*.999999 if kind=="control" else (2*np.sin(np.pi*dt/wave)/dt)**2
    count=2 if kind=="pair" else 1
    convert=lambda x: np.arcsin(.5*dt*np.sqrt(x))/(np.pi*dt)
    def solve():
        v=np.random.default_rng(109).normal(size=len(mass))
        return eigsh(a,k=count,sigma=shift,tol=1e-12,ncv=14,v0=v)
    def inspect(lam,u):
        rows={}
        for value,x in zip(lam,u.T,strict=True):
            error=np.linalg.norm(a@x-value*x)/value
            e=x/np.sqrt(mass)
            offset=(ny-1)*(nz-1)
            f=e[offset:offset+ny*(nz-1)].reshape(ny,nz-1)
            fraction=np.sum(f*f)/np.dot(e,e)
            sign=1 if np.sum(f*f[::-1])>0 else -1
            parity=np.linalg.norm(f-sign*f[::-1])/np.linalg.norm(f)
            delta=abs(convert(value)-convert(exact))
            valid=error<=1e-8 and fraction>=.65 and abs(np.linalg.norm(x)-1)<1e-10
            if kind=="pair":
                valid=valid and parity<=1e-6 and sign not in rows
            if kind=="control":
                valid=valid and delta<=1e-9
            rows[sign if count==2 else 0]=dict(f=convert(value),error=error,Ey=fraction,
                parity=parity if count==2 else None,analytic=delta if kind=="control" else None,ok=bool(valid))
        return rows
    return solve,inspect


def checkpoint(path,solve,acquire,settings):
    side=path.with_suffix(".sha256")
    if acquire and not path.exists():
        start=perf_counter()
        lam,u=solve()
        with path.open("xb") as f:
            np.savez_compressed(f,lam=lam,u=u,settings=settings,seconds=perf_counter()-start,
                               peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        with side.open("x") as f:
            f.write(digest(path))
    if digest(path)!=side.read_text():
        raise ValueError("Modified checkpoint")
    with np.load(path) as r:
        if r["settings"].item()!=settings:
            raise ValueError("Changed inputs")
        return r["lam"],r["u"],float(r["seconds"]),int(r["peak"])


def study(root,m,acquire,channels):
    single,pair=slices(m)
    checks,stages=[],[]
    seconds=peak=0
    def sample(k,kind,tensor,wave):
        nonlocal seconds,peak
        solve,inspect=cell(m,tensor,k,kind,wave)
        key=json.dumps([m,k,kind,wave,fd.digest(tensor),digest(PLAN),digest(Path(__file__))])
        path=root/f"gap{m}-{len(checks)}.npz"
        lam,u,wall,rss=checkpoint(path,solve,acquire,key)
        checks.append(digest(path))
        seconds+=wall
        peak=max(peak,rss)
        row=inspect(lam,u)
        stages.extend(row.values())
        if acquire:
            print(path.name,kind,round(wall,2),rss,[t["ok"] for t in row.values()],flush=True)
        return row
    test=sample(1.675,"control",np.full(single.shape,3.48**2),None)[0]
    bands=[]
    for c in channels:
        wave=c["wavelength_um"]
        ks=c["straight"]/wave+np.array([-.045,0,.045])
        modes=[]
        for kind,tensor,signs in (("single",single,[0]),("pair",pair,[1,-1])):
            rows=[sample(k,kind,tensor,wave) for k in ks]
            for s in signs:
                f=[r[s]["f"] for r in rows if s in r]
                fit=invert(f,ks,wave,.00065) if len(f)==3 else {}
                valid=bool(fit.get("interpolation") and test["ok"] and c["eligible"] and all(r[s]["ok"] for r in rows))
                modes.append(dict(fit,f=f,ok=valid))
        bands.append(dict(wavelength_um=wave,modes=modes,rows=compare(m,c,modes)))
    return dict(bands=bands,control=test,maximum_residual=max(t["error"] for t in stages),
                minimum_Ey=min(t["Ey"] for t in stages),maximum_parity=max(t["parity"] or 0 for t in stages),
                seconds=seconds,peak_KiB=peak,archive=fd.digest(np.array(checks,dtype="S64")))


def compare(m,c,modes):
    archive=json.loads((DOC/"hierarchy-straight-referenced.json").read_bytes())
    wave=c["wavelength_um"]
    q=2*np.pi/wave
    angle=lambda x: np.angle(np.exp(1j*x))
    rows=[]
    for ref in archive["straight_references"]:
        if (ref["mesh"],ref["wavelength_um"])!=(m,wave):
            continue
        ports={p["outgoing"].split("_")[1]:p for p in archive["ports"]
               if p["incoming"]==ref["launch"] and p["wavelength_um"]==wave}
        base=ref["reference_pass"] and all(p["comparisons"][f"cross_engine_{m}"]["eligible"] for p in ports.values())
        for i,s in enumerate((1,-1),1):
            row=dict(launch=ref["launch"],parity=s,status="inconclusive")
            rows.append(row)
            if not all(r["ok"] for r in (modes[0],modes[i])):
                continue
            delta=[]
            valid=base
            for solver,n in (("meep",c["straight"]),("fdtdx",modes[0]["index"])):
                b,d=[complex(*ports[x]["amplitudes"][solver+str(m)]["signed_device"]) for x in ("upper","lower")]
                h=complex(*ref[solver+"_H"])
                err=angle(q*19*n-np.angle(h))
                row[solver+"_straight"]=err
                valid=valid and abs(err)<=.12 and abs(b+s*d)**2>.02
                delta.append(np.angle((b+s*d)/h))
            estimate=q*4*((modes[i]["index"]-modes[0]["index"])-(c["parities"][i-1]["index"]-c["straight"]))
            actual=angle(delta[1]-delta[0])
            residual=angle(estimate-actual)
            row.update(predicted=estimate,measured=actual,residual=residual)
            if valid:
                row["status"]="pass" if abs(residual)<=.12 else "fail"
    if len(rows)!=4:
        raise ValueError("Missing direction")
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--mesh",type=int,choices=(16,20))
    g.add_argument("--output",type=Path)
    a=p.parse_args()
    if len(os.sched_getaffinity(0))!=1 or os.environ.get("OPENBLAS_NUM_THREADS")!="1":
        raise ValueError("Require single CPU")
    for name,h in json.loads(PLAN.read_bytes())["sha256"].items():
        if digest(Path(name))!=h:
            raise ValueError(name)
    models=json.load(gzip.open(DOC/"circuit-junction-prediction.json.gz"))["models"]
    data={m:study(a.root,m,a.mesh is not None,models[str(m)]["channels"])
          for m in ([a.mesh] if a.mesh else [16,20])}
    if a.output:
        with a.output.open("xb") as handle:
            handle.write(encoded(dict(code=digest(Path(__file__)),plan=digest(PLAN),runs=data,
                                      scipy=scipy.__version__,numpy=np.__version__)))
        for m,run in data.items():
            print(m,[r["status"] for b in run["bands"] for r in b["rows"]])
