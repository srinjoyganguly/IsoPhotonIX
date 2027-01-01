"""Evaluate fresh origins against all seven shifts, keeping the raw and calibrated tests apart."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scripts.slide16 import BASE, CASES, OUT, check, digest, inputs, old, s


def score(data):
    controls={}
    errors={}
    for name,delta,scale,y,w,cross in data:
        # First 8 old, last 8 new. Repeated oblique samples have unchanged means.
        h=delta[:2,:8].mean(1)-delta[:2,8:].mean(1)
        crop=np.diff(delta[:2,8:],axis=2)
        controls[name]=dict(miss=(abs(h)>.0005).tolist(),maximum=float(abs(h).max()),
                            crop=float(abs(crop).max()))
        pred=np.asarray(s.between.angular.slope.weights())@delta.mean(1)
        raw=pred[:,None]*scale
        errors[name]=[raw[...,None]-obs for obs in (np.array([y]),w)]
    def metric(z):
        return [int((abs(z)<=.30).sum()),z.size,float(abs(z).max())]
    calibrated={}
    for k in ("zero","quarter"):
        calibrated[k]=[metric(a[...,None]-b[...,None,:]) for a,b in zip(errors[k],errors["half"],strict=True)]
    return dict(controls=controls,raw={k:list(map(metric,v)) for k,v in errors.items()},calibrated=calibrated)


def review():
    prior,pins=inputs()
    grid,sources,audit=old.complete(Path("datasets"),BASE)
    original=s.PLAN.with_name("ring-slide01.json.gz")
    check(digest(original)=="008e84804bf484030c76be1dc046d799a29218296b19129144995192d5629de0"
          and json.loads(gzip.decompress(original.read_bytes()))["audit"]==audit,"original")
    new={r:np.full((3,2,8,2),np.nan) for r in grid}
    records={}
    for tag,(r,i,c,h,m) in CASES.items():
        path=OUT/(tag+".json")
        row=json.loads(path.read_bytes())
        check(row["case"]==tag and row["pins"]==pins,"wrong inputs")
        old.inspect(row["value"],i)
        new[r][h,i,m//2,c]=row["value"]["index"]
        records[tag]=digest(path)
    check(len(records)==192 and all(np.isfinite(x).all() for x in new.values()),"incomplete")
    for r,v in grid.items():
        grid[r]=np.concatenate([v,np.concatenate([new[r],v[:,2:]],axis=1)],axis=2)
    from hashlib import sha256
    return dict(pins=pins,code=digest(__file__),digest=sha256(json.dumps(records,sort_keys=True).encode()).hexdigest(),
                added={r:v.tolist() for r,v in new.items()},**score(old.differences(grid,sources)))


if __name__=="__main__":
    data=json.dumps(review(),separators=(",",":"),allow_nan=False).encode()
    with Path(sys.argv[1]).open("xb") as out:
        out.write(gzip.compress(data,mtime=0))
