"""Freeze differential transmission predictions without loading the new arc runs."""
import json
import sys
from pathlib import Path

import numpy as np

from scripts import review_angular01 as angles
from scripts.angular01 import check, digest, axis

PLAN = axis.EV/"arc01.md"
RADIUS = 3.1


def phase(r, k, d):
    # Reference x is at integer i on Ez, core tangent at nx/2 + 1/2.
    result = {}
    for model, index in angles.rules(d).items():
        value = k*(np.pi*RADIUS*index+d[0]/r)
        check(np.max(abs(value))<np.pi/2,"ambiguous differential phase")
        result[model] = value.reshape(-1,2).tolist()
    return result


def predict(data,r):
    pins = angles.run.registration(data,r)
    k = pins["k0"]
    quarter, receipt = angles.controls(data/"ring-angular01"/str(r),r,pins)
    prior = angles.slope.load
    a = np.asarray(prior("ring-oblique30")[str(r)]["index"])
    s = prior("ring-slope01")["meshes"][str(r)]
    zero = np.vstack((a[:,:,0]-a[:,:,1],prior("ring-tilt30")[str(r)]["delta"],s["delta"]))
    check(quarter.shape==zero.shape==(7,2),"incomplete set")
    return dict(k=k,scale_nm=s["scale_nm"],angular=receipt["registration"],
                inputs=receipt["cases"],phase_rad=[phase(r,k,d) for d in (zero,quarter)],
                axial=[d[0].tolist() for d in (zero,quarter)])


def forecast(data):
    return dict(plan=digest(PLAN),code=digest(__file__),review=digest(angles.__file__),
                meshes={str(r):predict(data,r) for r in (24,28)})


if __name__=="__main__":
    values=forecast(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("x") as f:
        json.dump(values,f,sort_keys=True,allow_nan=False,separators=(",",":"))
    for r,row in values["meshes"].items():
        print(r,[(np.min(p["cubic"]),np.max(p["cubic"])) for p in row["phase_rad"]])
