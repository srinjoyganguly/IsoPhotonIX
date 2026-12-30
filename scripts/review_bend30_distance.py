"""Predict withheld straight-guide signals from the interior spatial frequency."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import bend30_distance as d

c = d.c
N = np.arange(153)
TRAIN = (N>=16)&(N<=136)&(N%4!=0)
D = N/8
ORDER = ("E","H","EH")
OUTPUT = d.PLAN.with_name("circuit-bend30-distance.json.gz")


def fit(fields,frequency):
    """Eliminate the two complex coefficients per sample channel at each trial beta."""
    if any(v.ndim!=2 or len(v)!=153 or not np.isfinite(v).all() for v in fields):
        raise ValueError("Invalid measured planes")
    scales = [np.linalg.norm(v[TRAIN]) for v in fields]
    if not scales or min(scales)<=0:
        raise ValueError("Dark field")
    y = np.hstack([v/a for v,a in zip(fields,scales)])
    data = y[TRAIN]

    def design(x,b):
        v = np.exp(1j*b*x)
        return np.stack([v,v.conj()],axis=1)

    def solve(b):
        a = design(D[TRAIN],b)
        return np.linalg.solve(a.conj().T@a, a.conj().T@data)

    def objective(b):
        return np.linalg.norm(data-design(D[TRAIN],b)@solve(b))

    grid = 2*np.pi*frequency*np.linspace(1.45,3.48,1001)
    i = int(np.argmin([objective(k) for k in grid]))
    if i in (0,len(grid)-1):
        raise ValueError("Unguided or unbracketed spatial frequency")
    lo,hi = grid[i-1],grid[i+1]
    for _ in range(68):
        h = (hi-lo)/3
        if objective(lo+h)<objective(hi-h):
            hi -= h
        else:
            lo += h
    beta = (hi+lo)/2
    coeff = solve(beta)
    error = np.linalg.norm(y-design(D,beta)@coeff,axis=1)*np.sqrt(len(data)/len(scales))
    worst = int(N[~TRAIN][np.argmax(error[~TRAIN])])
    ratio = np.linalg.norm(coeff[1])/np.linalg.norm(coeff[0])
    # Independent diagnostic. A two-wave solution obeys a local three-point recurrence.
    j = N[TRAIN&(N%4==2)]
    cosine = np.vdot(y[j],y[j-1]+y[j+1]).real/(2*np.linalg.norm(y[j])**2)
    alt = float(8*np.arccos(cosine)) if abs(cosine)<1 else None
    return dict(beta=float(beta),reverse=float(ratio),worst=worst,error=float(error[worst]),
                recurrence_beta=alt,training_rms=float(np.sqrt(np.mean(error[TRAIN]**2))))


def load(q):
    row,old,prior = d.parent(q)
    folder = d.HOME/str(q)
    info = c.read(folder/"stage.json")
    t = info["stage"]
    if (info["key"]!=d.key(q) or info["raw"]!=c.sha(folder/"fields.npz")
            or not c.parent.settled(t,24) or len(info["cpu"])!=1):
        raise ValueError("Unverified measurement")
    with np.load(prior/"fields.npz") as a,np.load(folder/"fields.npz") as b:
        identical = t["steps"]==old["stage"]["steps"] and all(
            a[k].shape==b[k].shape and a[k].dtype==b[k].dtype and a[k].tobytes()==b[k].tobytes()
            for k in ("E1","H1","E3","H3"))
        arrays = {k:np.stack([b[k+str(j+10)].reshape(-1,3) for j in N]) for k in "EH"}
    f = c.model()["frequency_per_um"]
    through = np.asarray(row["H"])@[1,1j]
    records = {}
    for name in ORDER:
        fits = [fit([arrays[k][:,:,i] for k in name],freq) for i,freq in enumerate(f)]
        for v,h in zip(fits,through,strict=True):
            v["through_rad"] = float(np.angle(np.exp(19j*v["beta"])/h))
        records[name] = fits
    for name in ORDER:
        for v,both in zip(records[name],records["EH"],strict=True):
            v["spread_rad"] = 19*(v["beta"]-both["beta"])
            v["passed"] = (v["error"]<=.06 and v["reverse"]<=.10 and abs(v["through_rad"])<=.12
                           and abs(v["spread_rad"])<=.12)
    meta = dict(stage=c.sha(folder/"stage.json"),reference=row["reference"][0],fields=info["raw"],
                identical=identical,steps=t["steps"],resumes=t["resumes"],peak_kib=info["peak"],
                solver_seconds=sum(v[-1] for v in t["series"])+t["tail"],fits=records)
    return meta,np.column_stack([through,np.array(row["s"])[:,:2]@[1,1j]])


def report():
    (a,x),(b,y) = load(0),load(1)
    if min(abs(x).min(),abs(y).min())<=.02:
        raise ValueError("Weak channel")
    measured = np.angle(y/x)
    predictions = {}
    for name in ORDER:
        delta = np.array([v["beta"]-u["beta"] for u,v in zip(a["fits"][name],b["fits"][name],strict=True)])
        err = np.angle(np.exp(1j*(19*delta[:,None]-measured)))
        predictions[name] = dict(shift_rad=(19*delta).tolist(),error_rad=err.tolist(),
                                 passed=bool((abs(err)<=.12).all()))
    ready = all(v["identical"] and all(f["passed"] for group in v["fits"].values() for f in group)
                for v in (a,b))
    return dict(protocol=c.sha(d.PLAN),sampler=c.sha(Path(d.__file__)),review=c.sha(Path(__file__)),
        wavelength_um=(1/np.array(c.model()["frequency_per_um"])).tolist(),
        order="Rows follow wavelength. Columns straight H, left lower and upper. Half minus zero. "
              "Distances n/8 um. Worst is a withheld n. Beta in rad/um. Recurrence for diagnosis only.",
        training=int(TRAIN.sum()),withheld=int((~TRAIN).sum()),zero=a,half=b,
        measured_rad=measured.tolist(),no_motion_count=int((abs(measured)<=.12).sum()),
        prediction=predictions,controls=ready,supported=ready and all(v["passed"] for v in predictions.values()))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    args = p.parse_args()
    result = report()
    body = json.dumps(result,allow_nan=False,separators=(",",":")).encode()
    if args.write:
        with OUTPUT.open("xb") as f:
            f.write(gzip.compress(body,mtime=0))
    elif body!=gzip.decompress(OUTPUT.read_bytes()):
        raise ValueError("Different result")
    print(result["prediction"],result["controls"],result["supported"])
