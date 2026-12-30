"""Predict transmission phases using straight references and supermode splitting.

Retrospective. Powers and previous failures known. Freeze before scoring these
new complex residuals. Every coarse to fine pair and the padded 0 to +1/2 cell
translation. Use each first circuit for calibration only. Do not use any phase
of the second device in predicting it. Compare six native right-upper transmissions
by the original .035 power, .06 complex, .12 rad strong or .04 weak complex gates.
No claim about reflections, reciprocity or continuum convergence.

For B and C the bar and cross entries, rotate B+C and B-C by common phase plus
and minus splitting phase. Primary common phase equals the independently measured
straight phase change per length times the mask centreline outside the 4 um
parallel section, plus the mean Bloch phase change through that section. Lift H
to the branch nearest the mean-index change over 19 um. Reject if farther than
pi/2, or straight power differs from unity by over .035. Use the existing scaled
splitting, and compare parallel-only splitting, dropping the excess arc length,
straight phase alone and no intervention. Expect primary to pass all translated
transmissions. Score the six mesh transfers separately. Require every gate for
a pass. No fitting or phase correction of observations.
"""
import gzip
import json
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from scripts import bend30_bands as b
from scripts.review_bend_opposite import gates

DOC=Path("docs/verification")
NAMES="hierarchy-straight-referenced.json circuit-bend30.json.gz circuit-bend30-z.json.gz circuit-bend30-prediction.json.gz circuit-bend30-z-prediction.json.gz circuit-bend-opposite.json.gz circuit-junction-prediction.json.gz"
PIN="aff4337c211b34b7e26b8ce85f8f57d9ef4d08c8eba57ba9b556e0ecff68b786"


def lengths(polygon):
    a=np.array(sorted(polygon))
    x=a[::2,0]
    np.testing.assert_array_equal(x,a[1::2,0])
    np.testing.assert_allclose(a[1::2,1]-a[::2,1],.5,rtol=0,atol=1e-12)
    y=(a[::2,1]+a[1::2,1])/2
    u=np.r_[-9.5,x[abs(x)<9.5],9.5]
    v=np.interp(u,x,y)
    edge=np.hypot(np.diff(u),np.diff(v))
    low=np.isclose(abs(v),.312,atol=1e-12,rtol=0)
    return np.array([edge.sum(),edge[low[:-1]&low[1:]].sum()])


def predict(x,h,na,nb,wave,length):
    k=2*np.pi/wave
    gap=length[1]
    rate=k*np.mean(nb-na,axis=1)
    mismatch=np.angle(h*np.exp(-19j*rate))
    if max(abs(mismatch))>np.pi/2:
        raise ValueError("Ambiguous through phase")
    straight=19*rate+mismatch
    arc=(length[0]-gap)*straight/19+gap*rate
    axial=straight-gap*mismatch/19
    a,c=(v[:,0]-v[:,1] for v in (na,nb))
    if min(a)<=0 or min(c)<=0:
        raise ValueError("Parity")
    split=b.theta(x)*(c/a-1)
    parallel=.5*k*gap*(c-a)
    zero=np.zeros_like(wave)
    columns=[]
    for phase,delta in [(arc,split),(arc,parallel),(axial,split),(straight,split),(straight,zero)]:
        pair=(x*np.cos(delta[:,None])+1j*x[:,::-1]*np.sin(delta[:,None]))*np.exp(1j*phase[:,None])
        # Separate verification with the signed parity basis.
        f,g=(x@np.array([[1,-1],[1,1]])).T
        t=f*np.exp(1j*(phase+delta))
        s=g*np.exp(1j*(phase-delta))
        np.testing.assert_allclose(pair,np.stack([t-s,t+s],1)/2,atol=1e-13,rtol=0)
        columns.append(pair)
    return columns,max(abs(mismatch))


def study():
    files=[(DOC/name).read_bytes() for name in NAMES.split()]
    if sha256(b"".join(files)).hexdigest()!=PIN:
        raise ValueError("Archive")
    refs=json.loads(files[0])["straight_references"]
    data,z,band,zb,old,prior=[json.loads(gzip.decompress(v)) for v in files[1:]]
    model=b.c.model()
    wave=1/np.array(model["frequency_per_um"])
    left,right=map(lengths,model["polygons"])
    np.testing.assert_allclose(left,right,atol=1e-12,rtol=0)
    if abs(left[1]-4)>1e-12 or not z["controls_valid"]:
        raise ValueError("Unverified geometry or control")
    S,H,N={},{},{}
    for key in ("16","20","24","28","0","1"):
        if key in old:
            row=old[key]
            q=prior["models"][key]["channels"]
            if not row["settled"] or not all(v["eligible"] for v in q):
                raise ValueError(key)
            fits=[p for r in q for p in r["parities"]]
            h=[]
            for w in wave:
                ref,=[v for v in refs if v["launch"]=="right_upper" and v["mesh"]==int(key)
                      and v["wavelength_um"]==w and v["planes_um"]==[9.5,-9.5] and v["reference_pass"]]
                h.append(ref["meep_H"])
        else:
            if len(key)==1:
                row=z["stages"][int(key)]
                q=zb["cases"][int(key)]
                fits=q["fits"]
            else:
                row=data["stages"][key]
                q=band["modes"][key]
                fits=q["bands"]
            if not q["eligible"]:
                raise ValueError(key)
            h=row["H"]
        S[key]=b.column(row["s"])[:,:2]
        H[key]=np.array(h)@[1,1j]
        N[key]=np.array([v["index"] for v in fits]).reshape(3,2)
        if max(abs(abs(H[key])**2-1))>.035:
            raise ValueError(key)
    results={}
    for i,j in [*combinations(("16","20","24","28"),2),("0","1")]:
        x,y=S[i],S[j]
        try:
            predictions,offset=predict(x,H[j]/H[i],N[i],N[j],wave,left)
        except ValueError as reason:
            results[i+"/"+j]=dict(ineligible=str(reason))
            continue
        values=[]
        for v in [*predictions,x]:
            e=max(abs((v-y).ravel()))
            angle=max(abs(np.angle(v/y)).ravel())
            values.append([gates(v,y,True),e,angle])
        results[i+"/"+j]=[offset,values]
    return dict(code=sha256(Path(__file__).read_bytes()).hexdigest(),lengths_um=left.tolist(),pairs=results,
                order="Branch offset rad. Arc scaled, arc parallel, axial scaled, straight scaled, straight only, raw. "
                      "Gates by frequency then cross/bar, max complex and phase error rad, 0/1 is translated.")


if __name__=="__main__":
    data=b.encoded(study())
    with Path(sys.argv[1]).open("xb") as f:
        f.write(data)
