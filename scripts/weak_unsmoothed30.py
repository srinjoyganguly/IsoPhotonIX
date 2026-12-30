"""Controlled extension of vector-eme-weakmpb30-quad.json. Change mesh_size to 1,
all checks unchanged. Run 120 and 160 independently, then review. Require
|index-reference| and |160-120| <= 8e-5. Retain all earlier verdicts.
"""
import json, gzip, sys
from pathlib import Path
from unittest.mock import patch

from scripts.quad_weakmpb30 import b, r, m, limit, mpb, np, PLAN, PIN

root = m.ROOT/"quad1"
script = Path(__file__)
factory = mpb.ModeSolver


def solver(**kw):
    obj = factory(**dict(kw, mesh_size=1))
    if obj.mesh_size != 1:
        raise ValueError("Option")
    return obj


def run(stage):
    if m.sha(PLAN)!=PIN or m.read(PLAN)["runner"]!=m.sha(limit.__file__):
        raise ValueError("Protocol")
    limit.run(False)
    ref = json.loads(gzip.decompress((m.DOC/"vector-eme-weakcut30.json.gz").read_bytes()))["reference"]
    root.mkdir(exist_ok=True)
    with patch.object(mpb, "ModeSolver", solver):
        np.testing.assert_allclose(b.solve()[1], 1.5, atol=1e-8, rtol=0)
        rows = []
        for h in (120,160):
            if stage not in (str(h),"review"):
                continue
            old = r.one(h,8)
            with patch.object(r,"PLAN",script), patch.object(b,"ROOT",root):
                row = r.one(h,8,stage==str(h))
            name = f"{h}-8.npz"
            with np.load(root/name) as a, np.load(b.ROOT/name) as z:
                change = float(abs(a["epsilon"]-z["epsilon"]).max())
            rows.append(dict(row,epsilon=change,shift=row["n"]-old["n"],error=row["n"]-ref))
        print(rows)
        if stage=="review":
            drift = rows[1]["n"]-rows[0]["n"]
            print(drift, abs(drift)<=8e-5 and all(x["ok"] and abs(x["error"])<=8e-5 for x in rows))


if __name__=="__main__":
    if sys.argv[1:] not in (["120"],["160"],["review"]):
        raise SystemExit("Specify 120, 160 or review")
    run(sys.argv[1])
