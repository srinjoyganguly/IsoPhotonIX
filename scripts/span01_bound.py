"""Lower limit for a passive guide with bounded errors on two signed transmissions."""
import gzip
from importlib import util
import json
from pathlib import Path
import sys

import numpy as np
from scripts.launch_pair01 import digest, fit, require

DOC = Path("docs/verification")
EPS = .005


def bound(states, measured, nominal):
    check = fit(states, measured, nominal)
    a, t = np.column_stack(states[:2]), states[2]
    left, singular, vh = np.linalg.svd(a, full_matrices=False)
    inv = (vh.conj().T / singular) @ left.conj().T
    u = measured @ inv
    c = u @ t
    d = np.linalg.norm(t - a @ (inv @ t))
    gap = 1 - np.vdot(u, u).real
    require(gap > 1.e-12, "saturated passive response")
    radius = d * np.sqrt(gap)
    weights = inv @ (t + np.exp(1j*np.angle(c))*d*u.conj()/np.sqrt(gap))
    lower = abs(measured @ weights) - np.linalg.norm(t - a @ weights)
    exact = [max(0., lower)**2, (abs(c)+radius)**2]
    disk = check["both"]
    np.testing.assert_allclose([*exact, c.real, c.imag, radius],
                               [*disk["power"], *disk["center"], disk["radius"]], atol=1e-8, rtol=0)
    slope = float(np.linalg.norm(weights, 1))
    floor = float(max(0., lower - EPS*slope)**2)
    top = nominal * 10**.008
    return dict(check, weights=[[float(w.real),float(w.imag)] for w in weights],
                slope=slope, floor=floor, above=[bool(floor > top+x) for x in (0., .02)])


def review():
    path = DOC/"span01-result.json.gz"
    plan = digest(DOC/"span01-bound.md")
    require(plan=="3ef7e06d853aa84a418cd1767bde45a6c2114e07dd7eb7ad66abac5794f1ab4a", "changed bound")
    src = json.loads(gzip.decompress(path.read_bytes()))
    # Give the frozen two-input runner its own module namespace and study inputs.
    spec = util.find_spec("scripts.launch_pair01")
    require(digest(spec.origin)==src["projection"]==
            "a167649a5d9f4988ac8734f342c7d98a035a42838036b632effb8ad8fa70a013", "changed reducer")
    pair = util.module_from_spec(spec)
    spec.loader.exec_module(pair)
    arms = ("fixed", "wide")
    pair.CASES = {"span01-native/span-"+k:src[k]["spectrum"] for k in arms}
    pair.fit = bound
    result = pair.run()
    require(result["single"]==src["target"] and len(result["results"])==5, "beam or coverage")
    for i, row in enumerate(result["results"]):
        require(row["target"]==src["vendor"][i] and row["wavelength_um"]==src["wavelength_um"][i]
                and len(row["tests"])==8, "comparison")
        for test in row["tests"]:
            key = str(test["pitch"])+"x"+str(1+test["pad"])
            for k, which in zip(arms, ("first","second")):
                one = test.pop(which)
                require(abs(one["residual"]-src[k]["beam"][key][i])<=1e-9, "different beam")
                test[which] = one["power"]
        row["above_all"] = np.all([v["above"] for v in row["tests"]], axis=0).tolist()
    return dict(result, bound=plan, reducer=digest(__file__), primary=digest(path), epsilon=EPS)


if __name__=="__main__":
    data = json.dumps(review(), allow_nan=False, separators=(",",":")).encode()
    with Path(sys.argv[1]).open("xb") as out:
        out.write(gzip.compress(data,mtime=0))
