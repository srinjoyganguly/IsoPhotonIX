"""Predict output powers from two independently propagated Ey parities."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from scripts import bend30_clock as c, measure_coupled_bloch as mode
from scripts.predict_short_coupler import encoded, invert, verify
from scripts.review_bend_opposite import packet, column

PRED=c.PLAN.with_name("circuit-bend30-prediction.json.gz")


def cases(m):
    if m not in (24,28):
        raise ValueError(m)
    model=c.model()
    mode.inputs()
    for n in [1,2]:
        yield dict(mesh=m,k=1.675,sign=0,cells=n,pulse=1.675/3.48)
    for (wave,a),(u,b),f in zip(mode.straight(16),mode.straight(20),model["frequency_per_um"],strict=True):
        if u!=wave or 1/f!=wave:
            raise ValueError("Mismatched frequency")
        for s in (1,-1):
            for delta in (-.045,0.,.045):
                yield dict(mesh=m,k=(a+b)/2/wave+delta,sign=s,cells=1,pulse=f)


def collect(m,mp=None):
    root=c.ROOT/f"bands{m}"
    if mp:
        root.mkdir(exist_ok=True)
    checks=[]
    rows=[]
    manifests=[]
    samples=list(cases(m))
    for i,case in enumerate(samples):
        r,p=mode.stage(root,i,case,mp)
        with np.load(p) as raw:
            checks.append(verify(raw,case))
        rows.append(r)
        manifests.append(c.sha(p.with_suffix(".json")))
        if mp:
            print(m,i,r["seconds"],r["peak_KiB"],checks[-1]["failed"],flush=True)
    dt=abs(checks[0]["frequency"]-checks[1]["frequency"])
    ok=dt<=2e-5 and all(not r["failed"] for r in checks)
    bands=[]
    for i in range(2,len(rows),3):
        subset=samples[i:i+3]
        t=invert([r["frequency"] for r in checks[i:i+3]],[r["k"] for r in subset],1/subset[0]["pulse"],.00065)
        ok=ok and t["interpolation"]
        bands.append(t)
    return dict(eligible=bool(ok),bands=bands,repeat=dt,seconds=sum(r["seconds"] for r in rows),
                peak_KiB=max(r["peak_KiB"] for r in rows),failures=[r["failed"] for r in checks],
                frequencies=[r["frequency"] for r in checks],archive=sha256("".join(manifests).encode()).hexdigest())


def theta(x):
    cross,bar=x.T
    if np.min([abs(bar+cross)**2,abs(bar-cross)**2])<=.02:
        raise ValueError("Dark parity")
    return np.angle((bar+cross)/(bar-cross))/2


def predict(x,change,wave,split):
    angle=theta(x)
    cross,bar=x.T
    a,b=bar+cross,bar-cross
    result=[]
    for delta in (angle*change/split,4*np.pi*change/wave,np.zeros_like(angle)):
        plus,minus=a*np.exp(1j*delta),b*np.exp(-1j*delta)
        y=np.array([(plus-minus)/2,(plus+minus)/2]).T
        result.append(dict(power=(abs(y)**2).tolist(),theta=(angle+delta).tolist()))
    return result


def forecast():
    models=packet("circuit-junction-prediction")["models"]
    old=packet("circuit-bend-opposite")
    def baseline(m):
        rows=models[m]["channels"]
        if not old[m]["settled"] or not all(t["eligible"] for t in rows):
            raise ValueError(m)
        return np.array([t["parities"][0]["index"]-t["parities"][1]["index"] for t in rows])
    x=column(old["20"]["s"])[:,:2]
    split=baseline("20")
    wave=1/np.asarray(c.model()["frequency_per_um"])
    rows={"16":predict(x,baseline("16")-split,wave,split)}
    data={str(m):collect(m) for m in (24,28)}
    for m,r in data.items():
        if r["eligible"]:
            p,q=np.array([t["index"] for t in r["bands"]]).reshape(-1,2).T
            rows[m]=predict(x,p-q-split,wave,split)
    return dict(order="scaled, uniform only, unchanged. Each frequency then cross/bar",
                plan=c.sha(c.PLAN),script=c.sha(Path(__file__)),modes=data,models=rows)


if __name__=="__main__":
    if len(sys.argv)>1:
        mp=c.solver()
        mp.verbosity(0)
        print(collect(int(sys.argv[1]),mp))
    else:
        payload=encoded(forecast())
        if PRED.exists():
            if payload!=PRED.read_bytes():
                raise ValueError("Prediction changed")
        else:
            with PRED.open("xb") as f:
                f.write(payload)
