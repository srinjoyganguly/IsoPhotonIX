"""Compare signed bend and straight transmission changes across two spatial grids."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts import review_arc01 as arc, ring_between01 as rails
from scripts.angular01 import axis, check, digest

EVIDENCE=axis.EV
PINS={
    "bend-transfer01.md":"548c6949633981d92372a0298db94e43d459fb28a0f7caa8f297845a5a0b40c2",
    "arc01-score.json.gz":"8b500f26edbce6ee0803a52150ac9723207757c16f67c42924faf1c298b88032",
    "ring-between01.json.gz":"992560b3691a648450e198ca196e5fef2f38884c1099c0d2e3fb7b390865d1c4",
}
MESH=(24,28)
LENGTH=np.array([186/24,216/28])
TAGS=("zero","quarter","half")


def ports(r,j,row):
    values=[]
    peak=0.
    for role in arc.ROLES:
        prefix=arc.run.OUT/f"r{r}-z{j}-" if j<2 else arc.DATA/"ring-leakage"/f"r{r}-"
        with np.load(str(prefix)+role+".npz",allow_pickle=False) as data:
            for port in range(2):
                ey=data["basis_E_"+str(port)][:,1].sum(axis=(-1,-2))
                check(ey.shape==(5,) and np.all(ey.real>0) and np.max(abs(np.angle(ey)))<=1e-5,
                      "basis convention")
                peak=max(peak,float(np.max(abs(np.angle(ey)))))
        waves=row["records"][role]["results"]
        raw=np.array([complex(*d["out_ri"])/complex(*d["incident_ri"]) for d in waves])
        values.append([complex(*d["transmission_ri"]) for d in waves])
        np.testing.assert_allclose(values[-1],raw,rtol=1e-13,atol=0)
    return np.asarray(values),peak


def metric(error,ok,limit):
    # Directions, windows (last is the full record), crops, then prediction choices.
    flags=np.broadcast_to(ok[None,:,:,None],error.shape)
    def score(err,mask):
        hit=(abs(err)<=limit)&mask
        return dict(passed=int(hit.sum()),total=hit.size,eligible=int(mask.sum()),
                    eligible_miss=int((mask&~hit).sum()),
                    max_eligible=float(abs(err[mask]).max()) if mask.any() else None,
                    signed_extrema=[float(err.min()),float(err.max())])
    return dict(gates=score(error[:,:9],flags[:,:9]),full=score(error[:,9:],flags[:,9:]))


def phases(v,k,n,valid):
    check(v.shape==(2,3,10) and np.isfinite(v).all() and np.all(abs(v)>0)
          and n.shape==(2,2) and np.isfinite(n).all() and valid.shape==(2,10),"coverage")
    # The two straight samples span different physical distances.
    tr=v[1]/v[0]
    measured=np.angle(tr[0])
    expected=k*(n[1]*LENGTH[1]-n[0]*LENGTH[0])
    excess=k*(n[1]/28-n[0]/24)
    raw=np.angle(tr[1:]/tr[0])
    phi=raw[:,:,None]-excess
    reference=(measured[:,None]-expected)/(k*min(LENGTH))
    branch=(abs(measured[:,None])<np.pi/2)&np.all(abs(phi)<np.pi/2,axis=0)
    check(np.max(abs(expected))<np.pi/2,"straight forecast branch")
    usable=valid.all(axis=0)[:,None]&branch&(abs(reference)<=.0005)
    return phi,usable,dict(straight_rad=measured.tolist(),expected_rad=expected.tolist(),
                          reference_error=reference.tolist(),excess_rad=excess.tolist(),
                          raw_rad=raw.tolist(),corrected_rad=phi.tolist(),unambiguous=branch.tolist(),
                          parent=valid.tolist(),usable=usable.tolist())


def compare(dn,ok,kL,indices,study):
    out={}
    coarse,fine=[rails.angular.rules(a) for a in indices]
    for name in coarse:
        a,b=[v[name].reshape(-1,2) for v in (coarse,fine)]
        # Enumerate the full product of lateral choices but always match the physical crop.
        variations=(b[:,None]-a).reshape(-1,2).T
        delta=dn[...,None]-variations
        out[name]=dict(index=metric(delta,ok,.0005),phase=metric(kL*delta,ok,.1),
                       forecast=variations.tolist())
    pred=dn[...,None]*np.array(study["scale_nm"])
    check(pred.shape==(2,10,2,4) and len(study["windows_nm"])==9,"scale and window counts")
    err=pred-study["registered_nm"]
    fine=pred[...,None]-np.asarray(study["windows_nm"])
    # All signed residuals are the outer difference between the two stored vectors.
    return dict(rules=out,predicted_nm=pred.tolist(),registered=metric(err,ok,.30),
                observed_nm=study["registered_nm"],windows_nm=study["windows_nm"],
                windows=metric(fine.reshape(2,10,2,-1),ok,.30))


def main():
    check(all(digest(EVIDENCE/n)==h for n,h in PINS.items()),"registered digests")
    def restore(name,replay):
        doc=json.loads(gzip.decompress((EVIDENCE/name).read_bytes()))
        check(doc==json.loads(json.dumps(replay,allow_nan=False)),"source replay")
        return doc
    record=restore("arc01-score.json.gz",arc.review(EVIDENCE/"ring-quarter01.json.gz"))
    study=restore("ring-between01.json.gz",rails.review(arc.DATA))
    check(len(record["windows"])==10 and record["windows"][-1] is None,"windows")
    k24,k28=[arc.load(arc.run.FORECAST)["meshes"][str(r)]["k"] for r in MESH]
    check(k24==k28 and k24==2*np.pi/1.5483870967741937,"wavenumber")
    kL=k24*np.pi*arc.before.RADIUS
    cases=[rails.controls(arc.DATA,r)[0] for r in MESH]
    results={}
    for j,name in enumerate(TAGS):
        parent=[record["meshes"][str(r)]["stages"][j] for r in MESH]
        np.testing.assert_array_equal([p["length_um"] for p in parent],LENGTH)
        v,angles=zip(*(ports(r,j,p) for r,p in zip(MESH,parent,strict=True)))
        n=np.array([a[j] for a in cases])
        phi,ok,audit=phases(np.array(v),k24,n[:,0],np.array([p["usable"] for p in parent]))
        results[name]=dict(phase=audit,maximum_gauge_rad=angles,axial=n[:,0].tolist(),
                           **compare(phi/kL,ok,kL,n,study["values"][name]))
        print(name,results[name]["registered"]["gates"],results[name]["windows"]["gates"])
    return dict(pins=PINS,code=digest(__file__),k_per_um=k24,reference_um=LENGTH.tolist(),
                directions=arc.ROLES[1:],windows=record["windows"],results=results)


if __name__=="__main__":
    payload=json.dumps(main(),sort_keys=True,allow_nan=False,separators=(",",":")).encode()
    with Path(sys.argv[1]).open("xb") as stream:
        stream.write(gzip.compress(payload,mtime=0))
