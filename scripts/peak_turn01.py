"""Resolve independent sampled maxima without moving the official grid."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts import late_turn01 as late
from scripts.late_turn01 import band, axis, check, digest, native, predict

PLAN="8f12ccdb8c60cbc07b4829c94d6b226eca7539098c860402ce96e62274753490"
PARENT="0b940f938d2f47db7e47122795a24ed4f64679e34afa8e6f2e6b42b82b2c7745"
WAVES=(np.array([15254000,15517000,15790000])[:,None]+25*np.arange(-80,81))/1e7
COMMON=np.arange(0,161,40)
IDS=np.argmin(abs(band.W-WAVES[:,COMMON,None]),axis=-1)


def transform(folder,role,scale,port,side):
    _,path=native.read(folder,native.key(24,role,scale))
    with np.load(path,allow_pickle=False) as f:
        z=native.spectra(f,WAVES.ravel())[-1,:,port,side].reshape(WAVES.shape)
        base=native.spectra(f,band.W[IDS.ravel()])[-1,:,port,side].reshape(IDS.shape)
    np.testing.assert_allclose(z[:,COMMON],base,atol=1e-9,rtol=0)
    return z


def prefix(t,v,inc,s,n):
    basis=band.arc.BASIS
    ix=np.searchsorted(t,band.edges(s,n))
    end=ix[-1]
    result=[]
    for w,b in zip(WAVES.ravel(),inc.ravel(),strict=True):
        i=np.searchsorted(basis,w)
        f=(w-basis[i-1])/(basis[i]-basis[i-1])
        signal=(1-f)*v[:end,i-1]+f*v[:end,i]
        data=signal*np.exp(2j*np.pi*t[:end]/w)
        a=np.add.reduceat(data,np.r_[0,ix[:-1]])*t[0]/b
        result.append(a)
    return np.array(result)


def compare(x,y,w,stride):
    ids=np.arange(0,len(w),stride)
    p,q=[int(ids[np.argmax(abs(z[ids])**2)]) for z in (x,y)]
    check(0<p<len(w)-1 and 0<q<len(w)-1 and min(abs(x[p]),abs(y[q]))>=.02,"peak")
    fixed,change,phase=np.angle([y[q]/x[q],x[q]/x[p],y[q]/x[p]])
    check(abs(np.angle(np.exp(1j*(fixed+change-phase))))<=1e-9,"phase decomposition")
    return [p,q,1000*(w[q]-w[p]),abs(y[q])**2-abs(x[p])**2,phase,fixed,change]


def run(root,folder):
    parent=axis.EV/"late-turn01.json.gz"
    check(digest(parent)==PARENT and digest(axis.EV/"peak-turn01.md")==PLAN,"protocol")
    prior=json.loads(gzip.decompress(parent.read_bytes()))
    loc,_,t,v=late.inputs(root,1)
    inc=transform(loc,"bottom-reference",1,0,0)
    guesses={}
    for j,s in enumerate(band.SHIFTS):
        for n in band.LONG:
            a=prefix(t,v,inc,s,n)
            for m in (1,2):
                name=f"{m}-{n}"
                file=folder/f"24-2-{s}-{n}-{m}.npz"
                check(digest(file)==prior["files"][file.name],"raw forecast")
                outcomes=[predict(z[1:],m,71-n) for z in a]
                stable=sum(d[-1] for _,d in outcomes)
                y=(a.sum(1)+np.array([np.sum(z) for z,_ in outcomes])).reshape(WAVES.shape)
                with np.load(file) as raw:
                    np.testing.assert_allclose(y[:,COMMON],raw["train"].sum(1)[IDS],rtol=0,atol=1e-9)
                guesses.setdefault(name,[]).append((y,stable))
    loc,_,_,_=late.inputs(root,2)
    measured=transform(loc,"plus-half",2,2,1)/transform(loc,"bottom-reference",1,0,0)
    cases={}
    for name,values in guesses.items():
        rows=[]
        for (y,stable),old in zip(values,prior["cases"][name],strict=True):
            data=[]
            for w,u,z,peak in zip(WAVES,measured,y,old["peaks"],strict=True):
                coarse,a,b=[compare(u,z,w,q) for q in (40,2,1)]
                np.testing.assert_allclose(coarse[2:5],peak[:3],rtol=0,atol=1e-9)
                passes=(stable==WAVES.size and max(abs(a[i]-b[i]) for i in (0,1))<=2 and
                        all(abs(r[2])<=.30 and abs(r[3])<=.02 and abs(r[4])<=.10 for r in (a,b)))
                ok=passes and abs(coarse[5])<=.01 and coarse[6]/coarse[4]>=.90 if abs(coarse[4])>.10 else None
                data.append([coarse[5:],a[:5],b[:5],bool(passes),None if ok is None else bool(ok)])
            rows.append([stable,data])
        cases[name]=rows
        print(name,[v[0] for v in rows],sum(d[3] for _,items in rows for d in items),
              [d[4] for _,items in rows for d in items if d[4] is not None])
    return dict(plan=PLAN,prior=PARENT,code=digest(__file__),cases=cases)


if __name__=="__main__":
    data,forecasts,out=map(Path,sys.argv[1:])
    report=run(data,forecasts)
    with out.open("xb") as f:
        f.write(gzip.compress(json.dumps(report,allow_nan=False,separators=(",",":")).encode(),mtime=0))
