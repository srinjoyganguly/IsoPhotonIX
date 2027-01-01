"""Account for the remaining calibrated-power drift at fixed measured fields."""
import gzip
from itertools import permutations
import json
from unittest.mock import patch

import numpy as np


PLAN = "2092f3ec76581cf4d421d8501f22d2dabe7b3a70bc02fc7863f9bb27d6384f46"


def change(x,drift):
    if x.shape!=(2,4) or not (np.isfinite(x).all() and np.min(x)>0):
        raise ValueError("Positive powers required")
    increments = np.zeros(4)
    for seq in permutations(range(4)):
        working = x[0].copy()
        for j in seq:
            before = working.prod()
            working[j] = x[1,j]
            increments[j] += (working.prod()-before)/24
    np.testing.assert_allclose(increments.sum(),drift,rtol=0,atol=1e-12)
    frozen = np.empty((4,2))
    for j,k in np.ndindex(frozen.shape):
        a = x.copy()
        a[:,j] = x[k,j]
        frozen[j,k] = a[1].prod()-a[0].prod()
    mask = (abs(drift)>.005)&(abs(frozen).max(axis=1)<=.005)
    return dict(increments=increments.tolist(),held=frozen.tolist(),decisive=mask.tolist())


def study():
    from scripts import review_weaksource30 as old
    from scripts.review_weaksolid30 import archive
    from scripts import wire_weak01 as q
    m = old.m
    rule = m.DOC/"factor-weak01.json"
    conf = m.read(rule)
    if m.sha(rule)!=PLAN or m.sha(old.__file__)!=conf["factor"]:
        raise ValueError("Protocol")
    trials = []
    for label,name,root in (("native","flux",q.f.model.ROOT),("sheet","sheet",q.ROOT)):
        src = m.DOC/f"{name}-weak01.json.gz"
        if m.sha(src)!=conf[label]:
            raise ValueError("Reference")
        data = json.loads(gzip.decompress(src.read_bytes()))
        out = data if label=="native" else data["launch"]
        with patch.object(old.s,"stage",lambda r:root/f"r{r}"):
            scans = [old.factors(r,v) for r,v in zip(old.s.R,out["drives"],strict=True)]
        x = np.array([v["NFCMPI"] for v in scans])
        decisions = [change(x[:,i,:4],k[2]) for i,k in enumerate(out["drift"])]
        trials.append(dict(launch=label,scans=scans,trial=decisions,drift=out["drift"]))
    archive(dict(plan=PLAN,worker=m.sha(__file__),trials=trials),m.DOC/"factor-weak01.json.gz")


if __name__=="__main__":
    study()
