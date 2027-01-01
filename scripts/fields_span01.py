"""Common-node detector differences and independent vector cross products."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scripts import verify_metric_axial30 as v
from scripts.audit_span01 import require, sha


def load(folder):
    record=v.read(folder/"spectrum.json")
    data={}
    for role in ("reference","device"):
        file=folder/"native"/f"tidy3d-mirror-y-20nm-{role}-run-gpu.npz"
        require(sha(file)==record["native"][role]["raw_sha256"],"field source")
        with np.load(file,allow_pickle=False) as f:
            for k in v.AXES:
                np.testing.assert_array_equal(data.setdefault(k,f[k]),f[k])
            data[role]=f["upper"][-1,...,0].astype(complex)
            if role=="device":
                data["guide"]=f["output"][-1,:,:,0].astype(complex)
    return data,record["receiver_sha256"]


def differences(a,b):
    for k in v.AXES:
        if k!="upper_y_edges_um":
            np.testing.assert_array_equal(a[k],b[k])
    y,z=(row["upper_y_edges_um"] for row in (a,b))
    first,=np.flatnonzero(z==y[0])
    np.testing.assert_array_equal(y,z[first:first+len(y)])
    result={}
    for k in ("reference","device","guide"):
        x=a[k]
        t=b[k] if k=="guide" else b[k][...,first:first+len(y)-1]
        require(x.shape==t.shape and x.shape[:2]==(5,6),"mismatched planes")
        for name,part in (("E",slice(0,3)),("H",slice(3,6))):
            u=x[:,part].reshape(5,-1)
            w=t[:,part].reshape(5,-1)
            result[k+name]=(np.linalg.norm(w-u,axis=1)/np.linalg.norm(u,axis=1)).tolist()
    return result


def project(data,mode,arm):
    x,y,u,z,_=(data[k] for k in v.AXES)
    beam=v.area(x,y)
    area=v.area(u,z,True)
    p=arm["anchor"]
    g=np.array(p["gauge_real"])+1j*np.array(p["gauge_imag"])
    top=data["reference"]
    inc=np.array([-v.flux(f[:3],f[3:].conj(),2,beam).real/2 for f in top])
    ret=[v.reflection(f,top[i],beam,inc[i],g[i]) for i,f in enumerate(data["device"])]
    guided=[v.guide(f,mode[:,i],area,inc[i],g[i]) for i,f in enumerate(data["guide"])]
    expected=arm["full"]
    errors=[]
    for k,a in (("s11",ret),("s21",guided),("incident",inc)):
        if k=="incident":
            obs=np.array(expected["incident_power"])
        else:
            r=expected["spectrum"][k]
            obs=np.array(r["real"])+1j*np.array(r["imag"])
        v.close(a,obs)
        errors.append(float(max(abs(a-obs))))
    return errors


def run(root,report):
    from scripts.qualify_finite_metric import sdk_basis
    fixed,pin=load(root/"span01-native/span-fixed")
    mode,_=sdk_basis({k:fixed[k] for k in v.AXES})
    require(hashlib.sha256(mode.tobytes()).hexdigest()==pin,"receiver")
    out={}
    for name,loc in (("fixed","transverse/upper-transverse"),("wide","sheet/sheet-wide")):
        if name not in report:
            continue
        old,p=load(root/loc)
        new,q=(fixed,pin) if name=="fixed" else load(root/"span01-native/span-wide")
        require(p==q==pin,"different receivers")
        out[name]=dict(changes=differences(old,new),errors=project(new,mode,report[name]))
        if name=="wide":
            out["source"]=differences(fixed,new)
    return out


if __name__=="__main__":
    root,primary,dest=map(Path,sys.argv[1:])
    doc=dict(code=sha(__file__),primary=sha(primary),results=run(root,v.read(primary)))
    with dest.open("xb") as f:
        f.write(gzip.compress(json.dumps(doc,allow_nan=False,separators=(",",":")).encode(),mtime=0))
    print(doc["results"]["fixed"]["errors"])
