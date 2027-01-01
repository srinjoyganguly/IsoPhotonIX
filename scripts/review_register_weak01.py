"""Review the signed comparison and account for every registered offset."""
from itertools import combinations
from math import isfinite

COORDS = ("00", "10", "01", "11")
GATE = 8e-5


def diameter(values, ref):
    if set(values) != set(COORDS) or not all(isfinite(x) for x in (*values.values(),ref)):
        raise ValueError("Expected exactly four finite registrations")
    pairs = [values[b]-values[a] for a,b in combinations(COORDS,2)]
    errors = [values[a]-ref for a in COORDS]
    return dict(pairs=pairs, spread=max(values.values())-min(values.values()),
                envelope=[min(pairs),max(pairs)], errors=errors,
                pair_mask=[abs(x)<=GATE for x in pairs], index_mask=[abs(x)<=GATE for x in errors],
                mean=sum(values.values())/4)


def review():
    import gzip
    import json
    import numpy as np
    from scripts import register_weak01 as w

    old = w.bind(80)
    ref = json.loads(gzip.decompress((w.m.DOC/"vector-eme-weakcut30.json.gz").read_bytes()))["reference"]
    cases, fields = {}, {}
    for code in ("00","22","10","01","11"):
        stem = w.ROOT/f"block-80-{code}"
        if not stem.with_suffix(".json").is_file():
            raise ValueError("Missing r80 record")
        row = w.solve(80,*map(int,code),old)
        rec = w.m.read(stem.with_suffix(".json"))
        with np.load(stem.with_suffix(".npz")) as f:
            a,b,c,d = f["fields"][2]
            fields[code] = w.joint(np.stack([a,b,c,d]))
            weights = np.ones(len(w.c.T))
            weights[[0,-1]] = .5
            integral = ((a*d.conj()-b*c.conj()).real*np.outer(weights,weights)).sum()/400
            np.testing.assert_allclose(integral,row["power"],atol=1e-12,rtol=1e-12)
        cases[code] = dict(**row,f=rec["freq"][2],v=rec["velocity"][2],
                           material=rec["delta"],solver=rec["key"]["solver"])
    delta = cases["22"]["n"]-cases["00"]["n"]
    match = abs(np.vdot(fields["22"],fields["00"]))
    if cases["00"]["ok"] and cases["22"]["ok"]:
        raise ValueError("Positive parity controls require finer measurements")
    values = {k:cases[k]["n"] for k in COORDS}
    summary = diameter(values,ref)
    out = dict(plan=w.PLAN,worker=w.m.sha(w.__file__),review=w.m.sha(__file__),cases=cases,
               full_shift=delta,full_match=match,reference=ref,**summary,
               stopped=[120,160],passed=False)
    w.r.b.q.v.archive(out,w.m.DOC/"register-weak01.json.gz")


if __name__=="__main__":
    review()
