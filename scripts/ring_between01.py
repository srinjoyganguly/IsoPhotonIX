"""Bound mesh-shift errors for four tangent directions using the six loaded spectra."""
from fractions import Fraction as F
import gzip
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linprog

from scripts import review_angular01 as angular, ring_subbin30 as fine
from scripts.angular01 import check, digest, axis

PLAN=axis.EV/"ring-between01.md"
PINS={
    "ring-angular01":"da02999c998e3e0561d004fd36ddc385d6bce0c3476f5600a2c7d3c30b46f204",
    "ring-slope01":"3d20cd962dd53347e6855c63bda35cfb2c4fe157a05be11b9ac7c5940169b383",
    "ring-tilt30":"72fdba243d6f1a8970681d6593c935db4aec82b8f59af8dd1a09a526404e7df9",
    "ring-oblique30":"31cf8203740d35a089fb2316f89b4beb8edf42c247b2e30f5a26cb1c63ff66b2",
    "ring-quarter01":"84186c1ca284f1dd254252abbb63ec03641bf84efeb2ac4d57c1d3f2d2110d84",
    "ring-grid-z-result":"8c297256d35bfee59c2f89dd607114830f12dfd60f4dcd9bfacc255db242130e"}
MODES=("registered","last","windows")


def controls(data,r):
    k=str(r)
    def load(name):
        a=angular.slope.load("ring-"+name)
        return a.get("meshes",a)[k]
    old,new,history=map(load,("grid-z-result","quarter01","angular01"))
    start,tilt,slope=map(load,("oblique30","tilt30","slope01"))
    folder=data/"ring-angular01"/k
    cfg=angular.run.registration(data,r)
    _,row=angular.controls(folder,r,cfg)
    check(all(history[key]==v for key,v in row.items()) and start["controls"] and tilt["controls"],
          "old rail checks")
    half,quarter=map(np.asarray,(row["half_index"],row["quarter_index"]))
    direct=np.array([[json.loads((folder/f"{lab}-{c}-0.json").read_bytes())["value"]["index"]
                      for c in range(2)] for lab in ("tilt","tilt2")])
    zero=np.vstack([np.asarray(start["index"])[:,:,0],direct,np.asarray(slope["index"])[:,:,0]])
    np.testing.assert_allclose(zero[3:5]-half[3:5],tilt["delta"],rtol=0,atol=1e-8)
    (v,p),(u,_)= [fine.peaks(data,r,z,old) for z in (.5,0)]
    scale=1000*p["peaks_um"][1]/np.asarray(p["group_indices"])
    check(p["lambda_um"]==1.5483870967741937 and np.array_equal(scale,slope["scale_nm"]),"rail scale")
    paths=[]
    for role in ("plus-half","bottom-reference"):
        _,path=axis.read(data/"ring-quarter01"/k,axis.key(r,role))
        check(digest(path)==new["audit"]["timing"][role]["field_sha256"],"quarter port")
        paths.append(path)
    q=fine.resolved_centre(*paths,new["quarter"]["peaks"][1])
    for a,b in ((u,slope["fine_nm"]),(q,history["window_motion_nm"])):
        np.testing.assert_array_equal((a[:,None]-v).ravel(),b)
    registered=[1000*item[stage]["peaks"][1]["wavelength_um"]
                for item,stage in ((old,"zero"),(new,"quarter"),(old,"half"))]
    return np.array([zero,quarter,half]),np.array(registered),np.array([u,q,v]),scale


def vertices(mode):
    if mode=="free":
        return [list(map(F,row)) for row in np.eye(4,dtype=int).tolist()]
    h=F(7,25)
    m=F(527,1152)
    q=1-m
    x=(1,-1,-h,h)
    if mode=="second":
        points=[[i,m-i,j,q-j] for i,j in product((0,m),(0,q))]
    else:
        check(mode=="both","moment")
        points=[[(m+s*h*q)/2,(m-s*h*q)/2,j,q-j] for s,j in ((1,q),(-1,0))]
    for p in points:
        moments=[sum(t**i*v for t,v in zip(x,p,strict=True)) for i in range(3)]
        check(min(p)>=0 and moments[0]==1 and moments[2]==F(1,2) and
              (mode=="second" or not moments[1]),"moments")
    return points


def bounds(rows,mode="free"):
    # Each row represents one signed residual on the unit simplex.
    # Use HiGHS only to locate candidates. Recheck the witnesses as rationals.
    a=np.asarray([x[1] for x in rows])
    check(a.shape==(len(rows),4) and np.isfinite(a).all(),"simplex dimensions")
    v=vertices(mode)
    n=len(v)
    coeff=a@np.array(v,float).T
    result=linprog([0]*n+[1],np.c_[coeff,-np.ones(len(rows))],np.zeros(len(rows)),
                   [[1]*n+[0]],[1],bounds=[(0,None)]*n+[(None,None)],method="highs-ds")
    check(result.success,"linear program")
    def weights(raw):
        f=[F(max(float(v),0.)) for v in raw]
        check(sum(f)>0,"no witness")
        return [v/sum(f) for v in f]
    def dot(u,v):
        return sum(x*y for x,y in zip(u,v,strict=True))
    matrix=[list(map(F,entry)) for entry in a.tolist()]
    mix=weights(result.x[:n])
    w=[dot(mix,column) for column in zip(*v,strict=True)]
    upper=max(dot(w,row) for row in matrix)
    dual=weights(-result.ineqlin.marginals)
    coefficients=[dot(dual,col) for col in zip(*matrix,strict=True)]
    lower=min(dot(coefficients,vertex) for vertex in v)
    check(0<=upper-lower<F(1,10**7),"witness separation")
    proof=[dict(test=label,coefficients_nm=list(map(float,row)),weight=str(d))
           for (label,row),d in zip(rows,dual,strict=True) if d]
    return dict(lower_nm=float(lower),upper_nm=float(upper),candidate=list(map(str,w)),support=proof,
                excluded=lower>F(3,10),passes=upper<=F(3,10))


def evaluate(name,d,scale,observed,windows,rows):
    # Each of the three non-axial angles has independent choices of placement.
    check(d.shape[0]==4 and d.shape[-1]==2 and windows.shape==(9,),"comparison dimensions")
    crop=abs(np.diff(d,axis=-1)).ravel()
    settings={"registered":[observed],"last":windows[-1:],"windows":windows}
    rules={}
    w=angular.slope.weights()
    for model,weights in zip(("axial","linear","quadratic","cubic"),
                             ([1],[.5,.5],[39/128,11/72,625/1152],w),strict=True):
        value=weights[0]*d[0,0]
        for j,x in enumerate(weights[1:],1):
            value=value[None,...]+x*d[j].reshape((-1,)+(1,)*(value.ndim-1)+(2,))
        motion=value[...,None]*scale
        rules[model]=dict(range_nm=[float(motion.min()),float(motion.max())],
                          **{k:angular.slope.metric(motion[...,None]-v) for k,v in settings.items()})
    # On the simplex a worst choice exists at simultaneous componentwise extrema.
    # Keep both crops and every scale. The independent windows can likewise be
    # eliminated exactly for each sign, without averaging.
    for key,y in settings.items():
        for c,i,s in product(range(2),range(len(scale)),(-1,1)):
            extremes=(s*d[:,:,c]).max(axis=1)
            rows[key].append(([name,c,i,s],scale[i]*extremes-min(s*np.asarray(y))))
    return dict(registered_nm=float(observed),windows_nm=windows.tolist(),scale_nm=scale.tolist(),rules=rules,
                crop_max=float(crop.max()),crop_failures=int((crop>.0008).sum()),crop_count=len(crop))


def review(data):
    check(digest(PLAN)=="91e003fb359938a05bc0668e9ceff6cf7e35c4be9bf09aa3c981a8215bb7dd03" and
          all(digest(axis.EV/(n+".json.gz"))==s for n,s in PINS.items()),"source identity")
    cases={r:controls(data,r) for r in (24,28)}
    values={}
    within,between=({m:[] for m in MODES} for _ in range(2))
    def section(n,j):
        return n[j][[0,0,1,2,3,4,5,6]].reshape(4,2,2)
    for r,(n,p,f,scale) in cases.items():
        for j,label in enumerate(("zero","quarter")):
            name=f"{r}-{label}-minus-half"
            values[name]=evaluate(name,section(n,j)-section(n,2),scale,p[j]-p[2],
                                  (f[j,:,None]-f[2]).ravel(),within)
    (a,p,f,s),(b,q,g,t)=cases.values()
    for j,name in enumerate(("zero","quarter","half")):
        d=section(b,j)[:,:,None,:]-section(a,j)[:,None,:,:]
        values[name]=evaluate(name,d.reshape(4,4,2),np.r_[s,t],q[j]-p[j],
                              (g[j,:,None]-f[j]).ravel(),between)
    moment=digest(axis.EV/"ring-moments01.md")
    check(moment=="49538122fc7cf0b60bc01c4963f49c20fb6769530207748c59938494f5ecff3e","moment plan")
    tests={model:{k:dict(within=bounds(within[k],model),between=bounds(between[k],model),
                        joint=bounds(within[k]+between[k],model)) for k in MODES}
           for model in ("free","second","both")}
    return dict(plan=digest(PLAN),moment=moment,code=digest(__file__),inputs=PINS,values=values,bounds=tests)


if __name__=="__main__":
    root,out=map(Path,sys.argv[1:])
    record=review(root)
    with out.open("xb") as stream:
        stream.write(gzip.compress(json.dumps(record,sort_keys=True,allow_nan=False,separators=(",",":")).encode(),mtime=0))
    for name,row in record["values"].items():
        print(name,row["crop_max"],row["rules"]["cubic"]["windows"])
    for model,study in record["bounds"].items():
        for k,t in study.items():
            print(model,k,{x:d["lower_nm"] for x,d in t.items()})
