"""Score the four unfitted integration rules for the additional vertical position."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts import angular01 as run, ring_subbin30 as fine, review_slope01 as slope
from scripts.angular01 import digest,check,axis


def controls(folder,r,pins):
    def read(p):
        return json.loads(p.read_bytes())
    file = folder/"registration.json"
    check(read(file)==pins,"input manifest")
    cases = {}
    levels = np.full((7,2,3),np.nan)
    for name,i,j,h in run.cases():
        path = folder/(name+".json")
        row = read(path)
        expected = dict(case=name,registered=digest(file))
        value = row["value"]
        if name.endswith("dual"):
            expected["primal"] = cases[run.LABELS[i]+"-0-1"]
            check(0<value[0]<1e-5 and -1e-5<value[1]<0,"dual")
        else:
            if i<3:
                n,ev,te,err,overlap,gradient = np.asarray(value["steps"]).T
                target = (2*np.sin(pins["k0"]*pins["dt"]/2)/pins["dt"])**2
                check(n[-1]==value["index"] and min(n)>1.4441 and min(te)>.65 and max(err)<=1e-8
                      and min(overlap)>.95 and min(gradient)>0 and abs(ev[-1]/target-1)<=1e-8
                      and value["margin"]>=-2e-7 and value["gradient"]<=2e-6
                      and (i or value["epsilon"]<=2e-5),"axial or diagonal")
            elif i<5:
                n,te,overlap,gradient,err,mismatch = np.asarray(value["steps"]).T
                check(n[-1]==value["index"] and min(n)>1.4441 and min(te)>.65 and max(err)<=1e-8
                      and min(overlap)>.95 and min(gradient)>0 and abs(mismatch[-1])<=1e-8
                      and value["gradient"]<=2e-6,"2:1")
            else:
                slope.verify(value)
            levels[i,j,h] = value["index"]
        check(row["pins"]==expected,"modified "+name)
        cases[name] = digest(path)
    key = str(r)
    prior = slope.rail.prediction()
    check(digest(axis.EV/"ring-slope01.json.gz")=="3d20cd962dd53347e6855c63bda35cfb2c4fe157a05be11b9ac7c5940169b383",
          "old slope")
    old = slope.load("ring-slope01")
    check(old["forecast"]==prior,"slope forecast")
    levels[:3,:,2] = np.array(slope.load("ring-oblique30")[key]["index"])[:,:,1]
    levels[5:,:,2] = np.array(old["meshes"][key]["index"])[:,:,1]
    np.testing.assert_allclose(levels[3:5,:,0]-levels[3:5,:,2],
                               slope.load("ring-tilt30")[key]["delta"],atol=1e-8,rtol=0)
    d = levels[:,:,1]-levels[:,:,2]
    check(np.isfinite(d).all() and np.max(np.abs(np.diff(d)))<=.0008,"crop")
    return d,dict(registration=digest(file),cases=cases,quarter_index=levels[:,:,1].tolist(),
                  half_index=levels[:,:,2].tolist(),delta=d.tolist())


def rules(d):
    a,b,c,e = d[0],d[1:3],d[3:5,None],d[5:7,None,None]
    w = slope.weights()
    return dict(axial=a,linear=(a+b)/2,quadratic=39*a/128+11*b/72+625*c/1152,
                cubic=w[0]*a+w[1]*b+w[2]*c+w[3]*e)


def score(data,home,r,record):
    d,row = controls(home/str(r),r,run.registration(data,r))
    old,p = fine.peaks(data,r,.5,record)
    folder = data/"ring-quarter01"/str(r)
    traces = []
    for role in ("bottom-reference","plus-half"):
        _,path = axis.read(folder,axis.key(r,role))
        check(digest(path)==record["audit"]["timing"][role]["field_sha256"],"projections")
        traces.append(path)
    quarter = fine.resolved_centre(traces[1],traces[0],record["quarter"]["peaks"][1])
    scale = 1000*p["peaks_um"][1]/np.asarray(p["group_indices"])
    registered = record["quarter_minus_half"]
    check(registered["central_qualified"],"central windows")
    windows = (quarter[:,None]-old).ravel()
    row.update(window_motion_nm=windows.tolist(),registered_nm=registered["central_shift_nm"],
               forecasts={k:slope.motions(v,scale,registered["central_shift_nm"],windows)
                          for k,v in rules(d).items()})
    return row


if __name__=="__main__":
    root,home,path,out = map(Path,sys.argv[1:])
    result = json.loads(gzip.decompress(path.read_bytes()))
    from scripts import review_quarter01 as q
    check(result["forecast"]==q.spec.FINGERPRINT and result["reducers"][0]==digest(q.__file__),"quarter identity")
    report = dict(protocol=digest(run.PLAN),quarter=digest(path),code=digest(__file__),
                  meshes={r:score(root,home,int(r),result["meshes"][r]) for r in ("24","28")})
    with out.open("xb") as stream:
        stream.write(gzip.compress(json.dumps(report,sort_keys=True,allow_nan=False).encode(),mtime=0))
    for r,row in report["meshes"].items():
        print(r,row["forecasts"])
