"""Matched passive ringdown checks. t in um/c, f cycles/um, energy rates c/um."""
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import measure_ring_decay as m

OUT=m.PLAN.with_name("ring-decay.json.gz")
TIMES=(20,40,60)


def fit(t,y):
    from scipy.optimize import least_squares
    if not np.any(y):
        return "dark","dark"
    y=y/np.linalg.norm(y)
    dt=t[1]-t[0]
    duration=t[-1]-t[0]
    x=(t-t[0])/duration

    def residual(p):
        cycles,decay=p
        h=-x*decay
        a=np.exp(h-h.max()+2j*np.pi*x*cycles)
        mat=np.column_stack([a.real,a.imag])
        return mat@np.linalg.lstsq(mat,y,rcond=None)[0]-y

    def row(p):
        return [p[0]/duration,2*p[1]/duration,np.linalg.norm(residual(p))]

    # y[j]=a*y[j-1]+b*y[j-2]. Keep signed rates, even when a pole grows.
    (a,b),_,rank,_=np.linalg.lstsq(np.c_[y[1:-1],y[:-2]],y[2:],rcond=None)
    if rank<2:
        pole="rank"
    elif a*a+4*b>=0:
        pole="real"
    else:
        z=.5*(a+1j*np.sqrt(-a*a-4*b))
        pole=row(np.array([np.angle(z)/(2*np.pi),-np.log(abs(z))])*duration/dt)

    # Variable projection. Initialise independently from the three strongest
    # spectral peaks in the entire positive band, with zero initial decay.
    n=8*len(t)
    s=abs(np.fft.rfft(y,n))
    peaks=np.where((s[1:-1]>s[:-2])&(s[1:-1]>=s[2:]))[0]+1
    fits=[]
    for i in peaks[np.argsort(s[peaks])[-3:]]:
        r=least_squares(residual,[i*duration/(n*dt),0],
                        bounds=([0,-np.inf],[duration/(2*dt),np.inf]),max_nfev=300)
        if r.success and not r.active_mask.any():
            fits.append(row(r.x))
    return pole,min(fits,key=lambda p:p[2]) if fits else "unresolved"


def field_ok(energy,pair):
    return bool(energy>0 and all(isinstance(v,list) and v[1]>0 and abs(v[0]-1/1.55)<=.03
                and v[2]<=.05 and abs(v[1]/energy-1)<=.1 for v in pair)
                and abs(pair[0][1]/pair[1][1]-1)<=.05)


def reduce(a):
    energy=[]
    fields=[]
    flags=[]
    t=a[:,0]
    for start in TIMES:
        w=a[(t>=start-1e-10)&(t<=start+100+1e-10)]
        u=w[:,0]
        x=u-u.mean()
        k=-(x@np.log(w[:,4]))/(x@x)
        energy.append(k)
        for y in w[:,1:4].T:
            pair=fit(u,y)
            flags.append(field_ok(k,pair))
            fields.append(pair)
    v=np.array([[p[:2] if isinstance(p,list) else [np.nan]*2 for p in pair] for pair in fields])
    spread=[]
    for col in v.transpose(1,2,0):
        for vals in col:
            spread.append(np.ptp(vals)/vals.min() if np.all(vals>0) else None)
    ok=all(flags) and all(s is not None and s<=lim for s,lim in zip(spread,[.002,.05]*2))
    return dict(log_energy=energy,fields=fields,local=flags,spread=spread,passed=bool(ok)),v


def matched(values):
    # Shape [mesh, bus, receiver/window, estimator, (frequency,kappa)].
    # Compare every corresponding pair. Isolated and r20 are denominators.
    f,k=np.moveaxis(values,-1,0)
    extra=k[:,1]-k[:,0]
    def near(v,limit):
        a,b=v
        return (a>0)&(b>0)&(abs(a-b)<=limit*b)
    shift=near(f[:,::-1].swapaxes(0,1),.005)
    return dict(positive=int((extra>0).sum()),shift=int(shift.sum()),
                frequency=int(near(f,.01).sum()),rate=int(near(k,.10).sum()),
                excess=int(near(extra,.10).sum()))


def stage(root,r,bus):
    path=root/f"r{r}-{'loaded' if bus else 'isolated'}"
    p=path/"run.json"
    q=path/"samples.npy"
    rec=json.loads(p.read_bytes())
    a=np.load(q)
    if not (rec["script"]==m.sha(m.__file__) and rec["protocol"]==m.sha(m.PLAN)
            and rec["version"]=="1.35.0" and rec["mesh"]==r and rec["bus"] is bus
            and len(rec["cpu"])==1 and rec["samples"]==m.sha(q) and a.dtype==np.float64
            and a.shape[1:]==(5,) and np.isfinite(a).all() and np.all(a[:,4]>0)
            and 0<=a[0,0]<.126 and a[-1,0]>=160
            and abs(a[-1,0]+rec["source_end"]-.5*rec["steps"]/r)<1e-9
            and np.allclose(np.diff(a[:,0]),.125,atol=1e-10,rtol=0)):
        raise ValueError(path)
    d,v=reduce(a)
    print(path,d["log_energy"],sum(d["local"]),d["spread"],flush=True)
    return dict(d,receipt=m.sha(p)),v,rec["library"]


def report(root):
    import scipy
    data,v,libs=zip(*(stage(root,r,b) for r in (16,20) for b in (False,True)))
    if len(set(libs))!=1:
        raise ValueError("Different native builds")
    counts=matched(np.array(v).reshape(2,2,9,2,2))
    return dict(protocol=m.sha(m.PLAN),worker=m.sha(m.__file__),script=m.sha(__file__),
                numpy=np.__version__,scipy=scipy.__version__,order="16 20 / isolated loaded",
                rows="20:120 40:140 60:160 / north south east / recurrence nonlinear",
                columns="f kappa relative_L2",spread="range/min f,kappa per estimator, null if nonpositive",
                stages=data,counts=counts,
                passed=all(d["passed"] for d in data) and list(counts.values())==[36,36,36,36,18])


if __name__=="__main__":
    blob=json.dumps(report(Path("datasets/ring-decay")),allow_nan=False,separators=(",",":")).encode()
    print(blob.decode())
    if OUT.exists():
        if gzip.decompress(OUT.read_bytes())!=blob:
            raise ValueError("Changed result")
    else:
        with OUT.open("xb") as f:
            f.write(gzip.compress(blob,mtime=0))
