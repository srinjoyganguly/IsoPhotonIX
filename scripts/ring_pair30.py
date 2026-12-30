"""Separate loaded frequency motion from local marker motion. See ring-pair30.md."""
import gzip
import json
from itertools import product
from pathlib import Path

import numpy as np

from scripts.ring_grid_z import EV, checked_parent, digest, key, read
from scripts.qualify_loaded_ring_poles import finite_json


def markers(t,x,b,y,peak):
    if not all(np.isfinite(v).all() for v in (t,x,b,y)):
        raise ValueError("Invalid physical traces")
    waves=peak+np.arange(-80,81)/40
    def dft(t,x):
        return np.array([np.exp(2000j*np.pi*t[:n]/waves[:,None])@x[:n]*(t[1]-t[0])
                         for n in [int(f*len(t)) for f in (.8,.9,1)]])
    incident=dft(b,y[:,None])
    if np.min(abs(incident))<=.03*np.max(abs(incident)):
        raise ValueError("Weak incident")
    power=abs(dft(t,x)/incident)**2
    ids=np.argmax(power*[1,1,1,-1,1],axis=1)
    ok=np.all((ids>0)&(ids<160),axis=0)&(np.ptp(ids,axis=0)<=12)
    return waves[ids],ok


def fit(t,z,start,group,depth,peak):
    sel=(start<=t)&(t<=1800)
    late=(2150<=t)&(t<=2800)
    x=z/np.sqrt(np.mean(abs(z[sel])**2,axis=0))
    train=x[sel]
    dt=t[1]-t[0]
    n=len(train)-depth
    h=np.vstack([train[i:i+n,group].T for i in range(depth+1)])
    u,s,v=np.linalg.svd(h[:-len(group)],full_matrices=False)
    idx=np.rint((t[late]-t[sel][0])/dt)
    for rank in (8,10,12):
        a=u[:,:rank].conj().T@h[len(group):]@v[:rank].conj().T
        p=np.log(np.linalg.eigvals(a/s[:rank]))
        amps=np.linalg.lstsq(np.exp(np.arange(len(train))[:,None]*p),train,rcond=1e-12)[0]
        pred=np.exp(idx[:,None]*p)@amps
        def error(axis):
            return np.linalg.norm(pred-x[late],axis=axis)/np.linalg.norm(x[late],axis=axis)
        joint,each=error(None),error(0)
        freq=1/1.55-p.imag/(2*np.pi*dt)
        wave=1000/freq
        q=-np.pi*freq*dt/p.real
        active=(abs(wave-peak)<=1)&(q>=50)&(q<=20000)&((abs(amps)>=.02).sum(axis=1)>=2)
        yield rank,dict(accepted=joint<=.15 and np.all(each<=.25),joint=joint,each=each,
                        pair=np.sort(wave[active]),nm=wave,q=q,amps=abs(amps))


def run(path,r,row,label,archive):
    from scripts.identify_long_ring_poles import GROUPS,envelope,physical
    def load(role):
        m,file=read(path,key(r,role))
        if label=="zero" and m["arrays_sha256"]!=row["audit"]["timing"][role]["field_sha256"]:
            raise ValueError("Different acquisition")
        return physical(file),file
    (t,x,a),_=load("plus-half")
    (b,y,c),file=load("bottom-reference")
    peak=row[label]["peaks"][1]
    if not peak["qualified"] or not np.array_equal(a,c):
        raise ValueError("Centre or probe control")
    nm=1000*peak["wavelength_um"]
    with np.load(file) as f:
        marker,ok=markers(t,x,b,f["projections"][:,0,2,0],nm)
    tt,z,support=envelope(t,x)
    if support>=350 or tt[-1]<2800:
        raise ValueError("Time overlap")
    def rms(x):
        return np.sqrt(np.mean(x.astype(float)**2,axis=0))
    ratio=rms(x[(t>=2150)&(t<=2800)])/np.maximum(rms(y[b>=b[-1]-25]),1e-300)
    models={}
    for g,start,d in product(GROUPS,(350,500),(48,72)):
        for rank,m in fit(tt,z,start,GROUPS[g],d,nm):
            models[g,start,d,rank]=m
    archive[str(r)+label]=[[k,v] for k,v in models.items()]
    kept=[k for k,m in models.items() if m["accepted"] and len(m["pair"])==2]
    if len(models)!=96:
        raise ValueError("Incomplete observer coverage")
    summary=dict(noise=min(ratio),views=len(kept),forecast=sum(m["accepted"] for m in models.values()),
                 marker_valid=ok,marker_offsets_nm=bounds(marker-nm))
    good=len(kept)>=.9*96 and min(ratio)>=5 and all(
        set(a)==set(b) for a,b in zip(zip(*models),zip(*kept)))
    roots=None
    if kept:
        p=np.array([models[k]["pair"] for k in kept])
        split=p[:,1]-p[:,0]
        roots=np.column_stack((p,2/(1/p).sum(axis=1)))
        summary.update(roots=bounds(roots),separation=bounds(split))
        good &= min(split)>=.12 and np.ptp(split)<=.10 and max(np.ptp(p,axis=0))<=.15
        if r==24 and label=="half":
            ref=EV/"ring-long-pole-identification.json"
            if digest(ref)!="907fa77359b4d0719778201f4ea2ac5b1d9509bf1efb09c1eece0f03284a3c0e":
                raise ValueError("Changed long pair")
            long=json.loads(ref.read_bytes())
            for pole,line in zip(p.T,long["conditioned_pair_branches"],strict=True):
                good &= np.max(abs(pole[:,None]-line["wavelength_range_nm"]))<=.15
    summary["eligible"]=good
    return roots,marker,summary


def bounds(x):
    return np.round([x.min(axis=0),x.max(axis=0)],6)


def study(data):
    source=EV/"ring-grid-z-result.json.gz"
    if digest(source)!="8c297256d35bfee59c2f89dd607114830f12dfd60f4dcd9bfacc255db242130e":
        raise ValueError("Changed paired evidence")
    result,archive={},{}
    for mesh,row in json.loads(gzip.decompress(source.read_bytes()))["meshes"].items():
        r=int(mesh)
        h,a,left=run(checked_parent(data,r),r,row,"half",archive)
        z,b,right=run(data/"ring-grid-z"/mesh,r,row,"zero",archive)
        lo,hi=row["predictions"]["with_bend"]["range_nm"]
        def shifts(x,y,valid):
            m=(x[:,None]-y).reshape(-1,x.shape[1])
            return dict(nm=bounds(m),passes=valid&((m.min(0)>=hi-.30)&(m.max(0)<=lo+.30)),
                        misses=valid&((m.max(0)<lo-.30)|(m.min(0)>hi+.30)))
        markers_ok=left["marker_valid"]&right["marker_valid"]
        out=dict(half=left,zero=right,markers=shifts(b,a,markers_ok))
        if z is not None and h is not None:
            out["conditional"]=shifts(z,h,left["eligible"] and right["eligible"])
        result[mesh]=out
    return result,archive


if __name__=="__main__":
    import sys
    data,out=map(Path,sys.argv[1:])
    for file,obj in zip((out,out.with_suffix(".views.gz")),study(data)):
        with file.open("xb") as f:
            f.write(gzip.compress(json.dumps(finite_json(obj),allow_nan=False,separators=(",",":")).encode(),mtime=0))
