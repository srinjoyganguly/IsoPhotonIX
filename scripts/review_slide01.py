"""Re-evaluate the phase integral and its held-out offsets on the registered spectra."""
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from scripts import ring_slide01 as run
from scripts.ring_slide01 import between,check,digest


def array(known):
    # Lateral origins m=0 on all four directions, m=4 on non-axial ones.
    out=np.full((3,4,8,2),np.nan)
    out[:,:,0]=known[:,[0,1,3,5]]
    out[:,1:,4]=known[:,[2,4,6]]
    return out


def inspect(value,direction):
    trace=np.array(value["steps" if direction==2 else "trace"])
    n,te,overlap,slope,residual,err=trace.T
    check(1<=len(n)<=7 and abs(n[0]-1.93)<1e-14 and np.isfinite(trace).all() and min(n)>1.4441
          and min(te)>.65 and min(overlap)>.95 and min(slope)>0 and min(residual)>=0
          and max(residual)<=1e-8 and abs(err[-1])<=1e-8 and n[-1]==value["index"]
          and 0<=value["gradient"]<=2e-6,"root")
    # The 2:1 solver checks link bounds internally without returning their margins.
    if direction!=2:
        check(value["margin"]>=-2e-7,"margin")
    return np.array([min(n),min(te),min(overlap),min(slope),max(residual),abs(err[-1]),value["gradient"]])


def complete(data,home):
    path=home/"inputs.json"
    registered=json.loads(path.read_bytes())
    check(run.registration(data)==registered and digest(run.CONTROL)==
          "992560b3691a648450e198ca196e5fef2f38884c1099c0d2e3fb7b390865d1c4","registration")
    check(all(digest(run.a.EV/(n+".json.gz"))==s for n,s in between.PINS.items()),"control reports")
    cases=list(run.cases())
    check(len(set(cases))==len(cases)==316,"planned coverage")
    files={c:home/(run.name(c)+".json") for c in cases}
    check(all(p.is_file() for p in files.values()),"incomplete phases")
    source={r:between.controls(data,r) for r in (24,28)}
    grid={r:array(src[0]) for r,src in source.items()}
    receipts={}
    dual={}
    mismatch={}
    witnesses=[]
    for case,file in files.items():
        r,i,c,h,m,d=case
        row=json.loads(file.read_bytes())
        key=run.name(case)
        pins=dict(inputs=digest(path),case=list(case))
        ans=row["value"]
        if d:
            pins["root"]=receipts[run.name(case[:-1]+(0,))]
            check(0<ans[0]<1.e-5 and -1.e-5<ans[1]<0,"electric bracket")
            dual[key]=ans
        else:
            witnesses.append(inspect(ans,i))
            index=ans["index"]
            if m==0:
                mismatch[key]=float(index-grid[r][h,i,m,c])
                check(abs(mismatch[key])<=1e-8,"existing index")
            else:
                check(np.isnan(grid[r][h,i,m,c]),"duplicate offset")
                grid[r][h,i,m,c]=index
        check(row["pins"]==pins,"prior or input digest")
        receipts[key]=digest(file)
    check(len(mismatch)==len(dual)==8 and all(np.isfinite(a).all() for a in grid.values()),"coverage")
    stats=np.array(witnesses)
    audit=dict(registration=digest(path),brackets=dual,old_mismatch=mismatch,
               batch=sha256(json.dumps(receipts,sort_keys=True).encode()).hexdigest(),
               lower_index_te_overlap_slope=stats[:,:4].min(axis=0).tolist(),
               upper_residual_target_gradient=stats[:,4:].max(axis=0).tolist())
    return grid,source,audit


def differences(grid,source):
    for r,(n,p,f,scale) in source.items():
        for j,label in enumerate(("zero","quarter")):
            yield (f"{r}-{label}-minus-half",grid[r][j]-grid[r][2],scale,
                   p[j]-p[2],(f[j,:,None]-f[2]).ravel(),False)
    (_,p,f,s),(_,q,g,t)=source[24],source[28]
    for j,name in enumerate(("zero","quarter","half")):
        yield name,grid[28][j]-grid[24][j],np.r_[s,t],q[j]-p[j],(g[j,:,None]-f[j]).ravel(),True


def integrate(data):
    controls={}
    quadrature={}
    for name,d,*_ in data:
        check(d.shape==(4,8,2) and np.isfinite(d).all(),"index differences")
        v={k:d[:,start::stride,:].mean(axis=1,keepdims=True)
           for k,start,stride in (("even",0,2),("odd",1,2),("all",0,1))}
        np.testing.assert_allclose((v["even"]+v["odd"])/2,v["all"],rtol=0,atol=2e-16)
        crop=np.diff(d,axis=2)[:,:,0]
        other=(v["even"]-v["odd"])[:,0]
        controls[name]=dict(crop_max=float(np.max(abs(crop))),crop_misses=int((abs(crop)>.0008).sum()),
                            holdout=other.tolist(),holdout_misses=int((abs(other)>.0005).sum()))
        quadrature[name]=v
    valid=all(not row["holdout_misses"] and not row["crop_misses"] for row in controls.values())
    groups={}
    for k in ("even","odd","all"):
        within,between_rows=({m:[] for m in between.MODES} for _ in range(2))
        values={name:between.evaluate(name,quadrature[name][k],scale,y,window,
                                      between_rows if cross else within)
                for name,d,scale,y,window,cross in data}
        tests={model:{mode:{label:between.bounds(rows,model) for label,rows in
                       (("within",within[mode]),("between",between_rows[mode]),
                        ("joint",within[mode]+between_rows[mode]))}
                 for mode in between.MODES} for model in ("free","second","both")}
        groups[k]=dict(values=values,bounds=tests)
    def passes(model):
        for k,tag,m in product(groups,values,between.MODES):
            metric=groups[k]["values"][tag]["rules"][model][m]
            if metric["total"]!=metric["passed"]:
                return False
        return valid
    return dict(controls=controls,integral_controls=valid,groups=groups,
                passed={m:passes(m) for m in ("axial","linear","quadratic","cubic")})


if __name__=="__main__":
    data,home,out=map(Path,sys.argv[1:])
    grid,source,audit=complete(data,home)
    result=integrate(list(differences(grid,source)))
    report=dict(plan=digest(run.PLAN),code=digest(__file__),control=digest(run.CONTROL),audit=audit,
                order="vertical 0, 1/4, 1/2. Axis, diagonal, 2:1, 3:1. Translations 0 to 7. Two crops.",
                index={r:v.tolist() for r,v in grid.items()},**result)
    with out.open("xb") as f:
        f.write(gzip.compress(json.dumps(report,allow_nan=False,sort_keys=True,separators=(",",":")).encode(),mtime=0))
    print(result["passed"],result["integral_controls"])
    for key,row in result["groups"].items():
        print(key,[v["rules"]["cubic"]["windows"] for v in row["values"].values()])
