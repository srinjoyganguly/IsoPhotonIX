"""Registered analytical checks and a hypothetical embedded heater."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts import heat_volume as model

P=Path("docs/verification/heat-volume-protocol.json")
OUT=P.with_name("heat-volume.json.gz")
SIZE=np.array([6.,4.,3.])
BASE=np.array([6,5,4])


def norm(x):
    return np.max(np.abs(x))


def check(d):
    q=d["source_w"]
    faces=np.vstack((d["steady_outward_w"],d["outward_w"]))
    residual=faces.sum(axis=1)+np.r_[0,d["storage_w"]]-q
    return norm(residual/np.maximum(q,np.abs(faces).sum(axis=1)))


def run():
    import scipy
    def digest(p):
        return sha256(Path(p).read_bytes()).hexdigest()
    balance=[]
    bath=[300]*6
    def solve(*args):
        d=model.solve(SIZE,*args)
        balance.append(check(d))
        return d
    k,c=10.,2e6
    length=SIZE*1e-6
    rate=k*sum((np.pi/length)**2)
    tau=c/rate
    space,time,closed=[],[],[]
    for shape in (BASE,BASE*2,BASE*4):
        x,y,z=np.ogrid[tuple(slice(n) for n in shape)]
        g=np.sin(np.pi*(x+.5)/shape[0])*np.sin(np.pi*(y+.5)/shape[1])*np.sin(np.pi*(z+.5)/shape[2])
        discrete=k*sum((2*np.sin(np.pi/(2*shape))*shape/length)**2)
        ratio=discrete/rate
        exact=10*g
        semidiscrete=exact/ratio*(1-np.exp(-ratio))
        row=[]
        for steps in (8,16,32,64):
            r=solve(exact*rate,k,c,300,bath,[np.inf]*6,tau/steps,steps)
            data=r["temperature_k"]-300
            steady=r["steady_k"]-300
            factor=(1-(1+ratio/steps)**-np.arange(steps+1))/ratio
            closed.extend([norm(data-factor[:,None,None,None]*exact),norm(steady-exact/ratio)])
            row.append(norm(data[-1]-semidiscrete)/norm(semidiscrete))
        time.append(row)
        space.append(norm(steady-exact)/norm(exact))
    final=exact*(1-np.exp(-1))
    combined=norm(data[-1]-final)/norm(final)

    # Independent one-dimensional series resistance through the thickness.
    n=2*BASE
    z=(np.arange(n[2])+.5)*length[2]/n[2]
    half=length[2]/2
    flow=20/(half/2+half/10+1/5e5)
    target=320-flow*(np.minimum(z,half)/2+np.maximum(0,z-half)/10)
    watts=flow*length[0]*length[1]
    r=solve(np.zeros(n),np.where(z<half,2,10),c,300,bath[:4]+[320,300],[0]*4+[np.inf,5e5])
    layer=[norm(r["steady_k"]-target),norm(r["steady_outward_w"]/watts-[0,0,0,0,-1,1])]

    heater=[]
    monotone=True
    for a in (1,2):
        mask=np.zeros(BASE*2*a,bool)
        mask[4*a:8*a,4*a:6*a,3*a:5*a]=True
        q=1e-4*mask/(mask.sum()*np.prod(length/mask.shape))
        peaks=[]
        for steps in (40,80):
            r=solve(q,np.where(mask,15,1.4),np.where(mask,1.8e6,1.6e6),300,
                    bath,[0]*4+[np.inf,10],2e-6/steps,steps)
            f=r["temperature_k"]
            peaks.append(f[-1].max()-300)
            monotone &= bool(np.min(np.diff(f,axis=0))>=-1e-8 and np.max(f-r["steady_k"])<=1e-8
                             and abs(r["source_w"]-1e-4)<1e-15)
        heater.append([r["steady_k"].max()-300,*peaks])
    mesh=norm(np.array(heater[0])/heater[1]-1)
    delta=max(abs(u/v-1) for _,u,v in heater)
    p,q=[np.min(-np.diff(np.log2(x),axis=-1)) for x in (space,time)]
    gates=dict(balance=max(balance)<=1e-8,mesh=p>=1.8 and space[-1]<=.0035,
               temporal=q>=.9 and max(t[-1] for t in time)<=.005,combined=combined<=.006,
               exact=max(closed)<=1e-8,layer=layer[0]<=1e-8 and layer[1]<=1e-9,
               monotone=monotone,heater_mesh=mesh<=.05,heater_time=delta<=.02)
    return dict(protocol=digest(P),model=digest(model.__file__),script=digest(__file__),
                numpy=np.__version__,scipy=scipy.__version__,tau_s=tau,max_balance=max(balance),
                steady=space,time=time,orders=[p,q],combined=combined,discrete_k=max(closed),
                layer=layer,heater_peak_rise_k=heater,heater_mesh=mesh,heater_time=delta,
                gates={k:bool(v) for k,v in gates.items()})


if __name__=="__main__":
    blob=json.dumps(run(),allow_nan=False,separators=(",",":")).encode()
    print(blob.decode())
    if OUT.exists():
        if gzip.decompress(OUT.read_bytes())!=blob:
            raise ValueError("Replay mismatch")
    else:
        with OUT.open("xb") as stream:
            stream.write(gzip.compress(blob,mtime=0))
