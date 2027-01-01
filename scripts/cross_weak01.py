"""Cross measured weak-junction matrices with independent FEM propagation."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scripts import modal_weak01 as modal

PLAN = "a7178fd63e2ecb2c4da1a3ff20617c9cb9b2c01f7bb1be6a2c43636c54be13ff"
DOC = Path("docs/verification")


def phases(n):
    return np.exp(20j*modal.g.K*(n[...,None,:]+n[...,None]))


def split(face,n,fixed,fem):
    def peak(v):
        return abs(v).max()

    a,b = face
    p,q = phases(n)
    phase = (a+b)*(q-p)/2
    step = (b-a)*(p+q)/2
    total = b*q-a*p
    check = peak(phase+step-total)
    reference = peak(fixed*(q-p))
    z = phases(fem)
    cross = abs(b*z[:,None]-a*z[None,:]).max(axis=(-2,-1))
    power = max(peak(abs(k*v)**2-abs(k)**2) for k in (a,b) for v in (p,q,z))
    if not max(check,power)<=1e-12:
        raise ValueError("Transport identity")
    dominant = (peak(phase)>=5*peak(step) and peak(step)<=.02 and reference>.02
                and np.max(cross)<=.02)
    return dict(phase=peak(phase),step=peak(step),total=peak(total),fixed=reference,
                error=check,power=power,cross=cross.tolist(),dominant=bool(dominant))


def inspect(data,fixed,fem):
    scans = data["scans"]
    local = np.asarray([modal.face(v)[0] for v in scans])
    n = np.array([[w["n"][-1] for w in v["straight"]] for v in scans])
    out = split(local,n,fixed,fem)
    if abs(out["total"]-data["drift_20"])>1e-12:
        raise ValueError("Measured propagation")
    return out


def study(sheet):
    def sha(p):
        return sha256(Path(p).read_bytes()).hexdigest()

    def load(k):
        return json.loads(gzip.decompress((DOC/(k+".json.gz")).read_bytes()))

    plan = DOC/"cross-weak01.json"
    d = json.loads(plan.read_bytes())
    sources = dict(fem="vector-eme-index",modal="modal-weak01",grid="vector-eme-weakgrid30")
    if (sha(plan)!=PLAN or d["worker"]!=sha(modal.__file__) or
        any(sha(DOC/(v+".json.gz"))!=d[k] for k,v in sources.items())):
        raise ValueError("Control identities")
    old,base,grid = map(load,sources.values())
    if old["failed"] or not old["controls"] or not old["propagated"] or old["qualified"]:
        raise ValueError("Archived FEM")
    fem = np.array([[old["indices"][f"{kind}-{w}-{L}-{n}"] for w in (.5,.46)]
                    for L in (12,16) for kind,n in (("fem",20),("fem",28),("flip",28))])
    x,y = grid["levels"][-1]["face_common"]
    fixed = np.array(x)+1j*np.array(y)
    source = load("extent-weak01")
    guides = np.array([c["n"] for c in source["cases"]]).reshape(5,3,2)[[2,4]]
    difference = abs(guides[:,:,None]-fem).max(axis=2)
    record = dict(plan=PLAN,worker=sha(__file__),extent=sha(DOC/"extent-weak01.json.gz"),
                  checks=source["passed"],errors=difference.tolist(),
                  within=bool(difference.max()<=8e-5),native=inspect(base,fixed,fem))
    if sheet:
        record.update(launch=sha(DOC/"sheet-weak01.json.gz"),
                      sheet=inspect(load("sheet-weak01")["modal"],fixed,fem))
    return record


if __name__=="__main__":
    from scripts.review_weaksolid30 import archive
    if sys.argv[1:] not in (["native"],["sheet"]):
        raise ValueError("Launch")
    sheet = sys.argv[1]=="sheet"
    archive(study(sheet),DOC/("cross-sheet-weak01.json.gz" if sheet else "cross-weak01.json.gz"))
