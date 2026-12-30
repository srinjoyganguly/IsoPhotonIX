"""Repeat both meshes changing only the requested MPB mesh_size."""
import gzip
import json
import sys
from unittest.mock import patch

import numpy as np

from scripts import limit_weakmpb30 as limit, refine_weakmpb30 as r
from scripts.refine_weakmpb30 import b,m,mpb

PLAN=m.DOC/"vector-eme-weakmpb30-quad.json"
PIN="b99a38e59fba13814df98deaebc47fd4a1af5da7b9c502d405610517ce98b62a"
ROOT=m.ROOT/"quad9"


def study(stage):
    if m.sha(PLAN)!=PIN or m.read(PLAN)["runner"]!=m.sha(limit.__file__):
        raise ValueError("Protocol")
    limit.run(False)
    ref=json.loads(gzip.decompress((m.DOC/"vector-eme-weakcut30.json.gz").read_bytes()))["reference"]
    if stage=="120":
        ROOT.mkdir(exist_ok=True)
    factory=mpb.ModeSolver

    def solver(**kw):
        u=factory(**dict(kw,mesh_size=9))
        if u.mesh_size!=9:
            raise ValueError("Solver option")
        return u

    rows=[]
    with patch.object(mpb,"ModeSolver",solver):
        bulk=b.solve()[1]
        np.testing.assert_allclose(bulk,1.5,atol=1e-8,rtol=0)
        for h in (120,160):
            baseline=r.one(h,8)
            with patch.object(r,"PLAN",PLAN),patch.object(b,"ROOT",ROOT):
                row=r.one(h,8,stage==str(h))
            name=f"{h}-8.npz"
            with np.load(ROOT/name) as a,np.load(b.ROOT/name) as z:
                change=np.max(abs(a["epsilon"]-z["epsilon"]))
            rows.append(dict(row,epsilon=change,shift=row["n"]-baseline["n"],error=row["n"]-ref))
            if stage=="120":
                print(rows)
                return
    drift=rows[1]["n"]-rows[0]["n"]
    good=abs(drift)<=8e-5 and all(x["ok"] and abs(x["error"])<=8e-5 for x in rows)
    b.q.v.archive(dict(plan=PIN,worker=m.sha(__file__),bulk=bulk,rows=rows,drift=drift,
        effect=rows[1]["shift"]-rows[0]["shift"],passed=good),m.DOC/"vector-eme-weakmpb30-quad.json.gz")


if __name__=="__main__":
    if sys.argv[1:] not in (["120"],["160"],["review"]):
        raise SystemExit("Specify 120, 160 or review")
    study(sys.argv[1])
