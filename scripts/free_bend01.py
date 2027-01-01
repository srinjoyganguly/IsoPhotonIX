"""Spectrum of two identical isolated turns. No phase adjustment or group-index input."""
import cmath
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.signal import hilbert
from scipy.signal.windows import tukey

from scripts import bend_transfer01 as prior
from scripts.bend_transfer01 import arc, check, digest, EVIDENCE

PLAN="ff0389f4d86141e59ef9c25bda81ce9e3000bdb2df8cd8a729ea41dc95c3d273"
CONTROL="3dbcb840a5e3e7c2c929ecd852d88f53dbe0217c6b7854c6e796389f6e351674"
W0=1.5483870967741937
GRID=np.sort(np.r_[np.arange(29800,32201)/20000,W0])
K=int(np.searchsorted(GRID,W0))


class Pulse:
    def __init__(self,t,field,center,gate):
        self.t,self.field,self.center,self.gate=t,field,center,gate
        self.ix=slice(None)
        self.taper=np.ones_like(t)
        if gate:
            h,offset=gate
            self.ix=abs(t-center-offset)<=h
            self.taper=tukey(self.ix.sum(),alpha=.35)
        self.times=t[self.ix]
        self.basis=(t[1]-t[0])*self.taper[:,None]*field[self.ix]

    def spectrum(self,w):
        i=np.clip(np.searchsorted(arc.BASIS,w),1,4)
        f=(w-arc.BASIS[i-1])/(arc.BASIS[i]-arc.BASIS[i-1])
        amplitudes=np.exp(2j*np.pi*np.outer(1/w,self.times))@self.basis
        idx=np.arange(len(w))
        return amplitudes[idx,i-1]*(1-f)+amplitudes[idx,i]*f

    def scalar(self,w,verify=False):
        i=np.searchsorted(arc.BASIS,w)
        check(1<=i<=4,"basis range")
        f=(w-arc.BASIS[i-1])/(arc.BASIS[i]-arc.BASIS[i-1])
        a=np.exp(2j*np.pi*self.times/w)@self.basis
        value=(1-f)*a[i-1]+f*a[i]
        check(abs(value)>1e-10,"weak projection")
        good=True
        if verify:
            signal=self.field[:,i-1]*(1-f)+self.field[:,i]*f
            independent=(self.t[1]-self.t[0])*sum(
                s*b*cmath.exp(2j*np.pi*t/w) for s,b,t in zip(signal[self.ix],self.taper,self.times,strict=True))
            check(abs(independent-value)<=1e-11*max(1.,abs(value)),"independent pulse transform")
            if self.gate:
                good=arc.old.packet(self.t,abs(hilbert(signal)),self.center,*self.gate)["isolated"]
        return value,good


def trace(pulses,w):
    a=np.array([np.concatenate([p.spectrum(batch) for batch in np.array_split(w,12)]) for p in pulses])
    check(np.min(abs(a))>1e-10 and np.isfinite(a).all(),"scan range")
    return a[1::2]/a[::2]


def score(pulses,w,verify=False):
    data=[p.scalar(w,verify) for p in pulses]
    raw=np.array([row[0] for row in data])
    z=raw[1::2]/raw[::2]
    power=abs(z)**2
    # Maintain four independent flags for each zero, also at the anchor.
    valid=(int(all(b for _,b in data)) + 2*int(.9<=power[0]<=1.02)
           +4*int(np.all((power[1:]>=.5)&(power[1:]<=1.02)))+8*int(abs(z[1]-z[2])<=.005))
    return z,valid


def roots(pulses,scan,L,r,d,n):
    straight=scan[0]
    unwrapped=np.unwrap(np.angle(straight))
    advance=unwrapped-unwrapped[K]
    unit=scan[d]/straight*np.exp(-1j*(2*np.pi*n/W0+advance/L)/r)
    angle=np.unwrap(np.angle(unit))
    check(np.max(abs(np.diff(unwrapped)))<np.pi/4 and np.min(np.diff(angle))>-np.pi/4
          and np.max(np.diff(angle))<0,"branch or monotonicity")
    steps=np.flatnonzero((unit.imag[:-1]>=0)!=(unit.imag[1:]>=0))
    found=[]
    for k in steps:
        def function(w,audit=False):
            z,flags=score(pulses,w,audit)
            delta=advance[k]+np.angle(z[0]/straight[k])
            b=z[d]/z[0]*np.exp(-1j*(2*np.pi*n/W0+delta/L)/r)
            return (b,flags) if audit else b.imag
        w=brentq(function,GRID[k],GRID[k+1],xtol=1e-14)
        b,flags=function(w,True)
        check(abs(b.imag)/abs(b)<=1e-8,"root residual")
        found.append((1000*w,flags))
    i=int(np.argmin([abs(w-1000*W0) for w,_ in found]))
    check(0<i<len(found)-1,"missing neighbour")
    return found[i-1:i+2]


def solve(r,j,anchor,report):
    inputs=[]
    for role in arc.ROLES:
        t,waves,audit,g=arc.read(r,j,role)
        meta=report["records"][role]
        check(all(meta[k]==v for k,v in audit.items()),"source record")
        straight=role=="straight"
        inputs.extend([(t,waves[:,0,:,0],25),(t,waves[:,1,:,int(not straight)],60 if straight else 104)])
    out=np.zeros((2,10,2,3))
    flags=np.zeros_like(out,dtype=int)
    base=[]
    for k,gate in enumerate(arc.GATES):
        pulses=[Pulse(*item,gate) for item in inputs]
        scan=trace(pulses,GRID)
        z,checks=score(pulses,W0,True)
        expected=[complex(*report["records"][role]["results"][k]["transmission_ri"]) for role in arc.ROLES]
        np.testing.assert_allclose(z,expected,atol=1e-12,rtol=0)
        check((checks==15)==report["usable"][k],"parent gate")
        base.append(checks)
        for d in range(2):
            for c,n in enumerate(anchor):
                wl,code=zip(*roots(pulses,scan,report["length_um"],r,d+1,n))
                out[d,k,c]=wl
                flags[d,k,c]=code
    return dict(nm=out.tolist(),flags=flags.tolist(),anchor=base)


def estimates(raw):
    nm=np.array(raw["nm"])
    valid=(np.array(raw["flags"])==15)&(np.array(raw["anchor"])[None,:,None,None]==15)
    check(nm.shape==valid.shape==(2,10,2,3) and np.all(np.diff(nm)>0),"ordered roots")
    return nm,valid


def count(err,eligible):
    def one(a,mask):
        mask=np.broadcast_to(mask,a.shape)
        return [int((mask&(abs(a)<=.30)).sum()),int(mask.sum()),mask.size]
    return [one(err[:,:9],eligible[:,:9]),one(err[:,9:],eligible[:,9:])]


def compare(raw):
    def load(name):
        return json.loads(gzip.decompress((EVIDENCE/("ring-"+name+".json.gz")).read_bytes()))
    scores={}
    cases={}
    for r in prior.MESH:
        for j,tag in enumerate(prior.TAGS):
            key=str(r)+"-"+tag
            doc=load("quarter01" if j==1 else "grid-z-result")
            peaks=doc["meshes"][str(r)][tag]["peaks"]
            obs=1000*np.array([p["wavelength_um"] for p in peaks])
            nm,valid=estimates(raw[key])
            valid &= [p["qualified"] for p in peaks]
            cases[key]=(nm[...,1],valid[...,1])
            scores[key]=dict(peaks=count(nm-obs,valid),
                             spacing=count(np.diff(nm)-np.diff(obs),valid[...,1:]&valid[...,:-1]))
    shifts={}
    for key,source in load("between01")["values"].items():
        if "-minus-" in key:
            a,b=key.split("-minus-")
            b=a[:3]+b
        else:
            a,b="28-"+key,"24-"+key
        fine,ok=cases[a]
        coarse,other=cases[b]
        delta=fine-coarse
        shifts[key]=dict(registered=count(delta-source["registered_nm"],ok&other),
                         windows=count(delta[...,None]-source["windows_nm"],(ok&other)[...,None]))
    return scores,shifts


def main(home):
    check(digest(EVIDENCE/"free-bend01.md")==PLAN and digest(EVIDENCE/"bend-transfer01.json.gz")==CONTROL,
          "protocol and anchor")
    check(all(digest(EVIDENCE/n)==h for n,h in {**prior.PINS,**{
        k+".json.gz":v for k,v in prior.rails.PINS.items()}}.items()),"evidence")
    parent=json.loads(gzip.decompress((EVIDENCE/"arc01-score.json.gz").read_bytes()))
    lead=json.loads(gzip.decompress((EVIDENCE/"bend-transfer01.json.gz").read_bytes()))
    check(lead["k_per_um"]==2*np.pi/W0,"anchor wavelength")
    home.mkdir(exist_ok=False)
    cases={}
    for i,r in enumerate(prior.MESH):
        for j,tag in enumerate(prior.TAGS):
            key=str(r)+"-"+tag
            stages=parent["meshes"][str(r)]["stages"]
            case=solve(r,j,lead["results"][tag]["axial"][i],stages[j])
            (home/(key+".json")).write_text(json.dumps(case,allow_nan=False))
            cases[key]=case
            print(key,"anchor",case["anchor"],"flags",np.unique(case["flags"],return_counts=True))
    scores,shifts=compare(cases)
    return dict(plan=PLAN,anchor=CONTROL,code=digest(__file__),cases=cases,scores=scores,shifts=shifts)


if __name__=="__main__":
    payload=json.dumps(main(Path(sys.argv[1])),sort_keys=True,allow_nan=False,separators=(",",":"))
    with Path(sys.argv[2]).open("xb") as fh:
        fh.write(gzip.compress(payload.encode(),mtime=0))
