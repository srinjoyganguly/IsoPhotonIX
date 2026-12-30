"""Test an additional mesh on the common 8 µm aperture, retaining all prior failures."""
import gzip
import json
import sys
from unittest.mock import patch

PIN="69b886d5338e4ce983732df043b338bd2175e1ad4dd6b9dc28b0d1b498d3c786"


def compare(rows,ref):
    if len(rows)!=4:
        raise ValueError("Expected mesh sequence 80,120,160,200")
    n=[r["n"] for r in rows]
    shifts=[v-u for u,v in zip(n,n[1:])]
    errors=[v-ref for v in n]
    latest=abs(shifts[-1])<=8e-5
    reference=abs(errors[-1])<=8e-5
    local=all(r["ok"] for r in rows) and latest and reference
    return dict(n=n,shifts=shifts,errors=errors,latest=latest,reference=reference,
                local=local,successive=local and abs(shifts[-2])<=8e-5)


def run(acquire):
    import numpy as np
    from scripts import refine_weakmpb30 as r
    from scripts.refine_weakmpb30 import m,b,a,mpb
    a.bind()

    def path(name):
        return m.DOC/f"vector-eme-weakmpb30-{name}.json.gz"

    def load(p):
        return json.loads(gzip.decompress(p.read_bytes()))

    plan=m.DOC/"vector-eme-weakmpb30-limit.json"
    spec=m.read(plan)
    prior=[path(h) for h in (120,160)]
    cut,pitch=[m.DOC/f"vector-eme-weak{k}30.json.gz" for k in ("cut","pitch")]
    if (m.sha(plan)!=PIN or list(map(m.sha,prior))!=spec["prior"] or m.sha(b.PLAN)!=spec["direct"]
        or m.read(b.PLAN)["pins"]!=list(map(m.sha,[mpb._mpb.__file__,mpb.solver.__file__,cut,pitch]))
        or m.read(r.PLAN)["worker"]!=m.sha(b.__file__) or m.read(r.PLAN)["prior"]!=m.sha(r.OLD)):
        raise ValueError("Protocol")
    rows=[b.case(load(pitch)["rows"][3])]
    if rows[0]!=load(r.OLD)["rows"][-1]:
        raise ValueError("Coarse mesh")
    for h,p in zip((120,160),prior):
        receipt=load(p)
        row=r.one(h,8)
        if (row!=receipt["rows"][0] or receipt["plan"]!=m.sha(r.PLAN)
            or receipt["worker"]!=m.sha(r.__file__)):
            raise ValueError("Refinement")
        rows.append(row)
    bulk=b.solve()[1]
    np.testing.assert_allclose(bulk,1.5,atol=1e-8,rtol=0)
    with patch.object(r,"PLAN",plan):
        rows.append(r.one(200,8,acquire))
    out=compare(rows,load(cut)["reference"])
    b.q.v.archive(dict(plan=PIN,worker=m.sha(__file__),bulk=bulk,result=rows[-1],**out),path(200))


if __name__=="__main__":
    if sys.argv[1:] not in (["acquire"],["review"]):
        raise SystemExit("Specify acquire or review")
    run(sys.argv[1]=="acquire")
