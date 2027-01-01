"""Test whether training dips also recur in neighbouring spectral orders."""
import io
import json
from pathlib import Path
import sys

import numpy as np

from scripts import chip_mat01 as m

PIN = "a68fef9efc3e07b78bfe5f4bd7100cc3668d91bc465f6a88dddffe786f44dbc4"


def adjacent(left,centre,right):
    all_dips = sorted({int(x)+offset for line,offset in
                       zip((left,centre,right),(-1000,0,1000)) for x in line})
    return [b for a,b,c in zip(all_dips,all_dips[1:],all_dips[2:])
            if b in centre and 550<=b-a<=850 and 550<=c-b<=850 and abs(2*b-a-c)<=30]


def spectra(root,test,xy):
    from scipy.io import loadmat
    samples = m.scans(root,xy,test)
    extended = {}
    with m.archive(root,2 if test else 0) as z:
        for name in m.paths(z):
            raw = io.BytesIO(z.read(name))
            if test:
                i = int(name.split("/")[-2].rsplit("_",1)[1])-1
                key = tuple(xy[i])
                d = loadmat(raw,variable_names=["scanResults"])["scanResults"]["Data"].ravel()
                p = np.array([u[7400:10601,1] for u in d])
            else:
                _,x,y = Path(name).stem.rsplit("_",2)
                key = m.point(x[1:],y[1:])
                p = loadmat(raw)["power_matrix"][3400:6601].T
            extended[key] = p
    power = np.array([extended[tuple(v)] for v in xy]).transpose(1,0,2)
    np.testing.assert_array_equal(power[:,:,1000:2201],samples)
    return power


def models(spectra):
    for linear in (False,True):
        for row in spectra:
            masks,blocks = zip(*(m.gallery(row[:,k:k+1201],linear) for k in (0,1000,2000)))
            bad = np.any(masks,axis=0)
            events = [[[],[]] if flag else [adjacent(*line) for line in zip(*triplet)]
                      for flag,triplet in zip(bad,zip(*blocks))]
            yield bad,m.decisions(events)


def summarize(rows,a,b):
    result = []
    for item in rows:
        v = m.assess(item,a,b)
        counts = [[int(s[k],16).bit_count() for k in ("raw","smoothed","both")]+[s["subset"]]
                  for s in v["scores"]]
        result.append([v["available"],counts,v["lower"]])
    return result


def run(root,freeze):
    w = m.w
    plan = json.loads(w.checked(w.DOC/"comb-mat01-plan.json",PIN))
    w.checked(Path(m.__file__),plan["reader"])
    w.checked(w.DOC/"chip-mat01-train.json.gz",plan["primary"])
    xy = m.identity(root)
    training = list(models(spectra(root,False,xy)))
    n = len(xy)
    counts = [np.trace(v[:,:n].all(0)) for _,v in training]
    best = int(np.argmax(counts))
    if not counts[best]:
        raise ArithmeticError("No recurring pilots")
    a,b = m.choices(xy,training[best][1][:,:n].all(0))
    data = [a.tolist(),b.tolist(),[m.assess(r,a,b) for r in training]]
    raw = json.dumps(data,separators=(",",":"),sort_keys=True)
    result = dict(code=m.digest(__file__),selection=m.sha256(raw.encode()).hexdigest(),
                  best=best,keep=len(m.disjoint(a)),channels=summarize(training,a,b))
    if freeze:
        if json.loads(Path(freeze).read_bytes())!=result:
            raise ValueError("Changed selection")
        result = dict(training=m.digest(freeze),channels=summarize(models(spectra(root,True,xy)),a,b))
    return result


if __name__=="__main__":
    value = run(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)==4 else None)
    with Path(sys.argv[-1]).open("x") as out:
        json.dump(value,out,separators=(",",":"))
        out.write("\n")
