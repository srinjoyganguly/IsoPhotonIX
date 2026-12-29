"""Pre-registered grid-seeded refinement, evaluated on fresh wavelengths."""
import json
import gzip
from pathlib import Path

import numpy as np

from scripts import coating_adjoint as c

PLAN = c.PLAN.with_name("coating-refinement-protocol.json")


def sha(path):
    return c.sha256(Path(path).read_bytes()).hexdigest()


def refine():
    p = json.loads(c.PLAN.read_bytes())
    rule = json.loads(PLAN.read_bytes())
    prior = c.PLAN.with_name("coating-adjoint.json.gz")
    old = json.loads(gzip.decompress(prior.read_bytes()))
    if (sha(prior)!=rule["parent"] or sha(c.__file__)!=old["script"] or sha(c.PLAN)!=old["protocol"]
            or old["design_passed"] or not old["validated"]):
        raise ValueError("Unexpected starting point")
    n,w,b = p["indices"],p["training"],p["bounds"]
    seed = old["cases"]["grid"]["d_um"]
    x,history = c.optimise(n,seed,w,b)
    def score(d):
        return float(c.continuity(n,d,w)[0].mean())
    grid = min(c.itertools.product(np.linspace(*b,25),repeat=3),key=score)
    bands = [w,p["holdout"],rule["new"]]
    def profile(d):
        return np.array([c.continuity(n,d,band)[0].mean() for band in bands])
    candidate,base = map(profile,(x,grid))
    checked = c.audit(n,x,w)
    train_test = all(np.all(candidate[:2]<=v["mean"]) for v in old["cases"].values())
    passed = (train_test and np.all(candidate<.01) and np.all(candidate[[0,2]]<base[[0,2]])
              and np.all(np.array(checked)<=[1e-11,1e-11,2e-6,2e-7]))
    noise = np.random.Generator(np.random.PCG64(8123)).standard_normal((1024,4))
    all_w = np.sort(np.r_[w,p["holdout"]])
    return dict(protocol=sha(PLAN),script=sha(__file__),numpy=np.__version__,iterations=len(history),
                passed=bool(passed),checks=checked,order="train, prior test, fresh test",
                d_um=x.tolist(),mean=candidate.tolist(),grid_d_um=list(grid),grid_mean=base.tolist(),
                shared=c.spread(n,x,all_w,b,.003*noise[:,:1]+.002*noise[:,1:]),
                independent=c.spread(n,x,all_w,b,np.hypot(.003,.002)*noise[:,1:]))


if __name__=="__main__":
    print(json.dumps(refine(),allow_nan=False,indent=2))
