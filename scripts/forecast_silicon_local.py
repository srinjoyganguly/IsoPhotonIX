"""Freeze Jellison forecasts from the supplied calibration rows only."""
import argparse
import cmath
import gzip
import json
from pathlib import Path

import numpy as np

from backend.material_fit import FitLimits
from backend.material_fit_refinement import _TrainingProblem, _optimize
from scripts.check_silicon_reserved import DOC, ROOT, checked, digest

PLAN = DOC/"silicon-local-protocol.json"
PLAN_SHA = "c3a396e5aae92ddd74a9e6f2c8aa35946527a6cbd5d09a32371456f01872febb"


def split(a, b):
    grid = set(range(a,b+1,5))
    test = set(range(a+5,b,15))
    return sorted(grid-test), sorted(test)


def read(folder, requested):
    plan = json.loads(checked(PLAN,PLAN_SHA))
    raw = checked(folder/"jellison-source.yml",plan["yaml"]).split("data: |")[1]
    values = {}
    for line in raw.split("CONDITIONS:")[0].splitlines():
        if line.strip():
            w, n, k = line.split()
            i = round(float(w)*1000)
            if i in requested:
                if i in values or float(w)!=i/1000:
                    raise ValueError("Invalid wavelength")
                values[i] = [float(n),float(k)]
    if values.keys()!=requested:
        raise ValueError("Missing row")
    return values


def predict(rows, targets):
    n,k = np.array(list(rows.values())).T
    p = _TrainingProblem(np.array(list(rows))/1000,n,k,FitLimits(),"absolute-and-relative")
    (_,coef,_),z,_,_ = _optimize(p,2)
    modes = list(zip(coef[1:],*p.parameters(z),strict=True))
    def nk(w):
        f = 1/(w/1000)
        r = cmath.sqrt(coef[0]+sum(s*t*t/(t*t-f*f-1j*g*f) for s,t,g in modes))
        return [r.real,r.imag]
    return [nk(w) for w in targets]


def freeze(folder):
    forecasts = []
    for a,b,*parts in json.loads(checked(PLAN,PLAN_SHA))["bands_nm"]:
        train,test = split(a,b)
        values = read(folder,set(train))
        for lo,hi in [[a,b],*parts]:
            rows,targets = split(lo,hi)
            if not set(targets)<=set(test):
                raise ValueError("Changed split")
            nk = predict({w:values[w] for w in rows},targets)
            forecasts.append(dict(band=[lo,hi],test=targets,nk=nk))
    return dict(plan=PLAN_SHA,code=[digest(path) for path in (Path(__file__),
                ROOT/"backend/material_fit.py",ROOT/"backend/material_fit_refinement.py")],
                numpy=np.__version__,forecasts=forecasts)


def save(path, data):
    with path.open("xb") as f:
        f.write(gzip.compress(json.dumps(data,allow_nan=False,separators=(",",":")).encode(),mtime=0))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    save(args.output,freeze(args.folder))
