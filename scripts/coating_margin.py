"""Reserve a process margin before optimisation. Report paired process outcomes."""
import json
import gzip
from pathlib import Path

import numpy as np

from scripts import refine_coating as f, coating_adjoint as c

PLAN = c.PLAN.with_name("coating-margin-protocol.json")


def evaluate():
    rule = json.loads(PLAN.read_bytes())
    first = PLAN.with_name("coating-adjoint.json.gz")
    second = PLAN.with_name("coating-refinement.json")
    old = json.loads(second.read_bytes())
    base = json.loads(gzip.decompress(first.read_bytes()))
    if (f.sha(second)!=rule["parent"] or f.sha(first)!=json.loads(f.PLAN.read_bytes())["parent"]
            or f.sha(c.__file__)!=base["script"] or f.sha(c.PLAN)!=base["protocol"]):
        raise ValueError("Changed protocol or implementation")
    p = json.loads(c.PLAN.read_bytes())
    n,w,b = p["indices"],p["training"],p["bounds"]
    sigma = np.hypot(.003,.002)
    limits = b+np.array([1,-1])*3.5*sigma
    seed = base["cases"]["grid"]["d_um"]
    x,history = c.optimise(n,np.clip(seed,*limits),w,limits)
    err = c.audit(n,x,w)
    draws = np.random.Generator(np.random.PCG64(18914)).standard_normal((4096,4))
    def measure(d):
        return dict(d_um=list(d),means=[float(c.continuity(n,d,a)[0].mean()) for a in (w,rule["fresh"])],
                    shared=c.spread(n,d,rule["fresh"],b,.003*draws[:,:1]+.002*draws[:,1:]),
                    independent=c.spread(n,d,rule["fresh"],b,sigma*draws[:,1:]))
    controls = dict(grid13=seed,grid25=old["grid_d_um"],nominal=old["d_um"],margin=x)
    data = {key:measure(d) for key,d in controls.items()}
    row = data["margin"]
    passed = (max(row["means"])<=.002 and min(row[k]["wilson95"][0] for k in ("shared","independent"))>=.98
              and np.all(np.array(err)<=[1e-11,1e-11,2e-6,2e-7]))
    return dict(protocol=f.sha(PLAN),script=f.sha(__file__),checks=err,cases=data,
                limits_um=limits.tolist(),updates=len(history),passed=bool(passed),numpy=np.__version__)


if __name__=="__main__":
    print(json.dumps(evaluate(),separators=(",",":"),allow_nan=False))
