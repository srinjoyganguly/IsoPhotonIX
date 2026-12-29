"""Replay every thermal balance independently on the predeclared third mesh."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts import check_heat_volume as a

P=a.OUT.with_name("heat-fine-protocol.json")
OUT=P.with_name("heat-fine.json.gz")


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def run():
    d=json.loads(gzip.decompress(a.OUT.read_bytes()))
    if (digest(a.OUT)!=json.loads(P.read_bytes())["base"] or
            d["model"]!=digest(a.model.__file__) or d["script"]!=digest(a.__file__)):
        raise ValueError("Changed control")
    coarse,base=d["heater_peak_rise_k"]
    n=np.array([36,30,24])
    dx=np.array([6.,4.,3.])*1e-6/n
    dv=dx.prod()
    mask=np.zeros(n,bool)
    mask[12:24,12:18,9:15]=True
    q=mask*1e-4/1.2e-18
    k,c=np.where(mask,15.,1.4),np.where(mask,1.8e6,1.6e6)
    peaks=[]
    error=balance=0.
    ok=True
    for count in (40,80):
        dt=2e-6/count
        r=a.model.solve([6,4,3],q,k,c,300,[300]*6,[0]*4+[np.inf,10],dt,count)
        f,s=r["temperature_k"],r["steady_k"]
        peaks.append(f[-1].max()-300)
        ok &= bool(np.min(np.diff(f,axis=0))>=-1e-8 and (f-s).max()<=1e-8 and abs(r["source_w"]-1e-4)<1e-15)
        balance=max(balance,a.check(r))
        for temp,prev in [(s,s),*zip(f[1:],f)]:
            net=(q-c*(temp-prev)/dt)*dv
            for axis,h in enumerate(dx):
                t,u,v=[z.swapaxes(0,axis) for z in (temp,k,net)]
                gain=np.diff(t,axis=0)*dv/h**2*2*u[:-1]*u[1:]/(u[:-1]+u[1:])
                v[:-1]+=gain
                v[1:]-=gain
            net[:,:,0]-=dv/dx[2]*(temp[:,:,0]-300)*2*k[:,:,0]/dx[2]
            net[:,:,-1]-=dv/dx[2]*(temp[:,:,-1]-300)/(.1+.5*dx[2]/k[:,:,-1])
            error=max(error,abs(net).sum()/1e-4)
    rise=np.array([s.max()-300,*peaks])
    mesh=abs(base/rise-1)
    time=abs(peaks[0]/peaks[1]-1)
    contract=np.all(abs(base-rise)<abs(np.subtract(base,coarse)))
    return dict(protocol=digest(P),script=digest(__file__),peak_rise_k=rise.tolist(),
                contract=bool(contract),mesh=mesh.tolist(),time=time,source_monotone=ok,
                local=error,balance=balance,passed=bool(ok and contract and max(mesh)<=.05
                and time<=.02 and max(error,balance)<=1e-8))


if __name__=="__main__":
    print(json.dumps(run(),separators=(",",":"),allow_nan=False))
