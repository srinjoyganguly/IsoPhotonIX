"""Score every 3:1 prediction and integrate over four sampled lattice directions."""
from fractions import Fraction as F
import gzip
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from scripts import ring_slope01 as rail
from scripts.ring_mix30 import load, o, peaks

FORECAST = "2f25de042f071d82a9d6394105ca2c7eb7651168bcff80c8e738426557514854"


def area(p, r):
    """Clip a unit square in physical x,y against both faces. Return its area."""
    corners = [(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)]
    for sign in (-1,1):
        out = []
        for a,b in zip(corners,corners[1:]+corners[:1]):
            def dist(x,y):
                return sign*(p-x+3*y)-.2*r*np.hypot(1,3)
            u,v = dist(*a),dist(*b)
            if u<=0:
                out.append(a)
            if (u>0)!=(v>0):
                out.append(tuple(x+(y-x)*u/(u-v) for x,y in zip(a,b)))
        corners = out
    return .5*sum(a*d-b*c for (a,b),(c,d) in zip(corners,corners[1:]+corners[:1]))


def mask(r):
    p = []
    for i,c,off in product(range(2),(1.45,1.65),(-.5,1.5,0)):
        n = int(np.ceil(np.sqrt(10)*r*c))
        centre = 3.1*r*np.sqrt(10)-.5+i/2
        p.extend(np.arange(-n,n)+round(centre)-centre+off)
    analytic = rail.fraction(np.asarray(p),r)
    direct = np.array([area(v,r) for v in p])
    err = np.max(abs(direct-analytic))
    o.check(err<=1e-10,"dual cell fractions")
    return err


def verify(result):
    trace = np.asarray(result["trace"])
    n,t,x,s,e,w = trace.T
    o.check(1<=len(n)<=7 and np.isfinite(trace).all() and n[0]==1.93 and min(n)>1.4441
            and n[-1]==result["index"] and min(t)>.65 and min(x)>.95 and min(s)>0
            and min(e)>=0 and max(e)<=1e-8 and abs(w[-1])<=1e-8
            and 0<=result["gradient"]<=2e-6 and result["margin"]>=-2e-7,"eigenpair")


def metric(d,limit=.30):
    a = np.abs(d)
    o.check(np.isfinite(a).all(),"nonfinite prediction")
    return dict(passed=int(np.sum(a<=limit)),total=a.size,max_error=float(a.max()))


def motions(d,scale,registered,fine):
    m = d[...,None]*scale
    return dict(range_nm=[float(m.min()),float(m.max())],
                registered=metric(m-registered),windows=metric(m[...,None]-fine))


def weights():
    w = [F(v,2304) for v in (527,527,625,625)]
    x = (1,-1,F(-7,25),F(7,25))
    o.check([sum(v*t**k for t,v in zip(x,w)) for k in range(4)]==[1,0,F(1,2),0],"moments")
    return np.asarray(w,float)


def review(root,home,r,forecast):
    key = str(r)
    controls = {h:o.setup(root,r,h/2)[1] for h in (0,1)}
    rows = {}
    def row(case,h=0,**extra):
        path = home/f"{r}-{case}.json"
        data = json.loads(path.read_bytes())
        o.check(data["inputs"]==dict(controls[h],case=path.stem,forecast=FORECAST,**extra),"input pins")
        rows[case] = o.digest(path)
        return data["result"]
    index = np.zeros((2,2,2))
    diagnostics = []
    for i,j,h in np.ndindex(index.shape):
        result = row(f"{i}{j}{h}",h)
        verify(result)
        index[i,j,h] = result["index"]
        diagnostics.append(result)
    bracket = row("bracket",primal=rows["000"])
    o.check(0<bracket[0]<1e-5 and -1e-5<bracket[1]<0,"dual solve")
    delta = index[:,:,0]-index[:,:,1]
    crop = np.max(abs(np.diff(delta)))
    o.check(crop<=.0008,"crop")
    record = load("ring-grid-z-result")["meshes"][key]
    (a,p),(b,_) = [peaks(root,r,z,record) for z in (.5,0)]
    registered = 1000*(record["zero"]["peaks"][1]["wavelength_um"]
                       -record["half"]["peaks"][1]["wavelength_um"])
    fine = (b[:,None]-a).ravel()
    scale = 1000*p["peaks_um"][1]/np.asarray(p["group_indices"])
    base = load("ring-oblique30")[key]
    tilt = load("ring-tilt30")[key]
    o.check(base["controls"] and tilt["controls"] and len(fine)==9 and len(scale)==2,"old controls")
    axis,diag1,diag2 = -np.diff(base["index"],axis=-1)[:,:,0]
    w = weights()
    uniform = (w[0]*axis + w[1]*np.array([diag1,diag2]) +
               w[2]*np.asarray(tilt["delta"])[:,None,:] + w[3]*delta[:,None,None,:])
    predictions = {}
    for name,expect in forecast.items():
        d = np.asarray(expect)[None,...]-delta.reshape((2,)+(1,)*(np.ndim(expect)-1)+(2,))
        predictions[name] = dict(index=metric(d,.0005),motion_nm=metric(d[...,None]*scale))
    return dict(inputs=rows,mask_error=mask(r),bracket=bracket,crop_error=crop,diagnostics=diagnostics,
                index=index.tolist(),delta=delta.tolist(),registered_nm=registered,fine_nm=fine.tolist(),
                scale_nm=scale.tolist(),forecast=predictions,direct=motions(delta,scale,registered,fine),
                cubic=motions(uniform,scale,registered,fine))


def run(root,home):
    p = home/"forecast.json"
    forecast = rail.prediction()
    o.check(o.digest(p)==FORECAST and json.loads(p.read_bytes())==forecast,"unregistered")
    return dict(forecast=forecast,sha256=FORECAST,reducer=o.digest(__file__),
                meshes={str(r):review(root,home,r,forecast["predicted"][str(r)]) for r in (24,28)})


if __name__=="__main__":
    data = run(Path(sys.argv[1]),Path(sys.argv[2]))
    raw = json.dumps(data,sort_keys=True,allow_nan=False).encode()
    with Path(sys.argv[3]).open("xb") as stream:
        stream.write(gzip.compress(raw,compresslevel=9,mtime=0))
    for r,row in data["meshes"].items():
        print(r,{k:row[k] for k in ("mask_error","crop_error","forecast","direct","cubic")})
