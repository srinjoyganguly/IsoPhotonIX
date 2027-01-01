"""Repeat the legacy, mirror-quadrature and modal decisions on distinct currents."""
import gzip
import json

import numpy as np
from scripts import sheet_weak01 as x
from scripts.sheet_weak01 import f,modal


def paired(native,changed,old,new):
    """Use the same denominator and wavenumber convention within each launch."""
    def power(row):
        return np.asarray(row["drift"])[:,2]
    before,after = map(power,(native,changed))
    n = []
    for a,b in zip(old["scans"],new["scans"],strict=True):
        if a["r"]!=b["r"]:
            raise ValueError("Mesh order")
        for u,v in zip(a["straight"],b["straight"],strict=True):
            if u["w"]!=v["w"]:
                raise ValueError("Guide order")
            n.append([u["error"][-1],v["error"][-1]])
    if len(n)!=4 or not np.isfinite(n).all():
        raise ValueError("Straight errors")
    improved = [abs(b)<abs(a) for a,b in n]
    return dict(error=n,closer=improved,weak=all(improved[1::2]),
                drift=[before.tolist(),after.tolist()],
                reduced=bool(max(abs(after))<max(abs(before))),stable=bool(max(abs(after))<=.005))


def assess(s,cases,scores,mirrors,scans):
    from scripts.review_weaksolid30 import compare
    m = s.m
    native,old = [json.loads(gzip.decompress((m.DOC/(k+"-weak01.json.gz")).read_bytes()))
                  for k in ("flux","modal")]
    grid = m.DOC/"vector-eme-weakgrid30.json.gz"
    if m.sha(grid)!=old["reference"]:
        raise ValueError("Original junction")
    x0,x1 = json.loads(gzip.decompress(grid.read_bytes()))["levels"][-1]["face_common"]
    ref = np.array(x0)+1j*np.array(x1)
    legacy = compare({},cases)
    (a,p),(b,q) = map(modal.face,scans)
    mesh = modal.compare(a,b,True)
    links = [modal.compare(ref,k,False) for k in (a,b)]
    delta = abs(p-q).max()
    ok = (all(t["passed"] and t["n_ok"] for scan in scans for t in scan["straight"]) and
          all(t["late"] for scan in scans for t in scan["step"]) and delta<=.02 and
          all(t["passed"] for group in [mesh,*links] for t in group))
    trial = dict(scans=scans,mesh=mesh,reference=links,drift_20=delta,ok=bool(ok))
    contrast = paired(native,legacy,old,trial)
    masks = json.loads(gzip.decompress((m.DOC/"map-weak01.json.gz").read_bytes()))
    readout = all(v["paired"] and v["closed"] for v in scores) and all(t["passed"] for t in mirrors)
    joint = (legacy["passed"] and trial["ok"] and readout and contrast["weak"] and
             contrast["stable"] and contrast["reduced"] and masks["converged"])
    return dict(id=s.key(),worker=m.sha(__file__),launch=legacy,samples=scores,mirrors=mirrors,
                modal=trial,comparison=contrast,readouts=readout,joint=bool(joint))


def study(mp,s,material,rows):
    cases,scores,mirrors,scans = [],[],[],[]
    for r in s.R:
        checks,lines,steps = [],[],[]
        for a,b in s.PAIRS:
            old,e,h,v = x.drive(mp,s,material,rows,"verify",r,a,b)
            checks.append(old)
            scores.extend(e)
            mirrors.extend(h)
            if v is not None:
                lines.append(v)
        cases.append((r,s.stage(r),checks))
        basis = x.profiles(s,r,rows)
        for a in s.W:
            data,ids = modal.samples(s,r,a,960-a,basis)
            base,_ = modal.samples(s,r,a,a,basis)
            steps.append(modal.step(a,data,base,ids))
        scans.append(dict(r=r,straight=lines,step=steps))
    return assess(s,cases,scores,mirrors,scans)


if __name__=="__main__":
    from scripts.review_weaksolid30 import archive
    with f.model.session() as (mp,s,material,_):
        with x.branch(mp,s,x.prepare(mp,s,material,False)) as rows:
            archive(study(mp,s,material,rows),s.m.DOC/"sheet-weak01.json.gz")
