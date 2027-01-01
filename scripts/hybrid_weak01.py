"""Unfitted external propagation of the measured seven-micrometre junctions."""
from hashlib import sha256
from itertools import product
import gzip
import json
from pathlib import Path

import numpy as np
from scripts import modal_weak01 as m, span_weak01 as s

PLAN = "f7c001f6faa213fef408bfbe22b58e51c3ca42ec260067e0515b3470d8f88818"
DOC = Path("docs/verification")
GRID = np.array(np.meshgrid(*[np.arange(201)/10]*2)).reshape(2,-1).T


def dense(a,k):
    d = np.zeros((len(GRID),2,2),complex)
    d[:,(0,1),(0,1)] = np.exp(1j*GRID*k)
    v = d@a@d
    np.testing.assert_allclose(v[0],a,atol=1e-12,rtol=0)
    np.testing.assert_allclose(v[-1],a*np.exp(20j*np.add.outer(k,k)),atol=1e-12,rtol=0)
    return v


def peak(x):
    a = np.ravel(x)
    return a[abs(a).argmax()]


def bounds(a,k,b,h):
    """Complex reference k allowed on the first side only."""
    if np.any(np.imag(h)!=0) or not np.all(np.abs(a*b)>0):
        raise ValueError("Undefined phase or unsupported attenuation")
    delta = h.real-k.real

    def sum2(v):
        return np.add.outer(v,v)

    def ends(u):
        return [20*sum2(t(u,0)) for t in (np.minimum,np.maximum)]

    # Each interval contains the original angle. Crossing ±π saturates the maximum.
    lo,hi = np.angle(b/a)+np.array(ends(delta))
    angle = np.clip(np.where(abs(lo)>abs(hi),lo,hi),-np.pi,np.pi)
    radius = np.hypot(abs(a)-abs(b),2*np.sqrt(abs(a*b))*np.sin(angle/2))
    x,y = dense(a,k.real),dense(b,h)
    gap = radius-np.max(abs(y-x),axis=0)
    lip = .05*sum2(abs(delta))*np.minimum(abs(a),abs(b))
    if not np.all((gap>=-1e-12)&(gap<=lip+1e-12)):
        raise ValueError("Phase envelope")

    # An imaginary beta adds a radial distance bounded by its endpoint excursions.
    v = dense(a,k) if np.any(k.imag) else x
    radii = abs(a)*np.exp(ends(-k.imag))
    upper = radius+np.max(abs(radii-abs(a)),axis=0)
    i,j = (0,1),(1,0)
    row = np.array([peak(abs(b[i,j])**2-radii[:,i,j]**2),peak(angle[i,j]),
                    upper[i,i].max(),peak(abs(b[i,i])/radii[:,i,i]-1),upper.max()])
    sampled = [peak(abs(y[:,i,j])**2-abs(v[:,i,j])**2),peak(np.angle(y[:,i,j]/v[:,i,j])),
               abs(y[:,i,i]-v[:,i,i]).max(),peak(abs(y[:,i,i])/abs(v[:,i,i])-1),abs(y-v).max()]
    if not np.all(abs(np.array(sampled))<=abs(row)+1e-12):
        raise ValueError("Sampled envelope")
    return row,sampled


def group(pairs,mesh):
    rows,dense_rows = map(np.array,zip(*(bounds(*x,*y) for x,y in pairs)))
    worst = np.argmax(abs(rows),axis=0)
    limits = [.005,.08,.001,.25,.02] if mesh else [.02,.08,.01,.25,.02]
    return dict(count=len(rows),worst=worst.tolist(),extrema=rows[worst,np.arange(5)].tolist(),
                dense=[peak(v) for v in dense_rows.T],ok=bool(np.all(abs(rows)<=limits)))


def study():
    def sha(p):
        return sha256(Path(p).read_bytes()).hexdigest()

    def read(k):
        return json.loads(gzip.decompress((DOC/(k+".json.gz")).read_bytes()))

    plan = DOC/"hybrid-weak01.json"
    if sha(plan)!=PLAN or any(sha(k)!=v for k,v in json.loads(plan.read_bytes())["pins"].items()):
        raise ValueError("Protocol")
    data = read("span-review-weak01")
    grid = read("vector-eme-weakgrid30")
    old = read("vector-eme-index")
    base = grid["levels"][-1]
    if (data["worker"]!=sha(s.__file__) or not grid["propagation"] or not base["passed"]
        or old["failed"] or not old["propagated"] or not old["controls"]):
        raise ValueError("Controls")

    def decode(v):
        return np.array(v[0])+1j*np.array(v[1])
    reference = decode(base["face_common"]),decode(base["beta"])
    fem = [m.g.K*np.array([old["indices"][f"{kind}-{w}-{L}-{n}"] for w in (.5,.46)])
           for L in (12,16) for kind,n in (("fem",20),("fem",28),("flip",28))]
    result = dict(plan=PLAN,worker=sha(__file__),source=sha(DOC/"span-review-weak01.json.gz"),
                  prior_fem=old["qualified"],local=data["bilateral"])
    ports,raw = [],[]
    for line in data["scans"][1]:
        a,t = m.face(dict(straight=line["straight"],step=line["step"][::-1]))
        k = m.g.K*np.array([v["n"][-1] for v in line["straight"]])
        np.testing.assert_allclose(dense(a,k)[-1],t,atol=1e-12,rtol=0)
        ports.append(a)
        raw.append(k)
    for name,Z in (("raw",[[raw[0]],[raw[1]]]),("hybrid",[fem,fem])):
        x,y = [[(a,k) for k in v] for a,v in zip(ports,Z)]
        mesh = group(product(x,y),True)
        ref = group(product([reference],x+y),False)
        beta = np.array([k for _,k in x+y+[reference]])
        diam = abs(beta[:,None]-beta).max()/m.g.K
        good = data["bilateral"] and mesh["ok"] and ref["ok"] and diam<=8e-5
        result[name] = dict(mesh=mesh,reference=ref,diameter=diam,passes=bool(good))
    return result


if __name__=="__main__":
    from scripts.review_weaksolid30 import archive
    archive(study(),DOC/"hybrid-weak01.json.gz")
