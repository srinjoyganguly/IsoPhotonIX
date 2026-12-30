"""Verify all static branches and any admitted matched time-domain study."""
import gzip
import json

import numpy as np

from scripts.retry_weaksolid30 import PLAN,m,s,use
from scripts.measure_weaksolid30 import q
from scripts import review_weak30 as original
from scripts import retry_weaksolid30 as driver

RULE=m.DOC/"vector-eme-weaksolid30-reaction.json"


def readout(root,row):
    a=row["input_width_nm"]
    def load(c):
        with np.load(root/s.tag(a,c)/"aperture-5.npz") as f:
            if f["x_um"][0]!=-1.25:
                raise ValueError("Reflection plane")
            return f["fields"][-1,0],f["weights"]
    u,w=load(960-a)
    v,t=load(a)
    np.testing.assert_array_equal(w,t)
    r=original.reaction(u,v,w)
    z=complex(*row["Meep_r"])
    return [abs(r-z),abs(abs(r)-abs(z))/abs(z)]


def maps():
    out={}
    for name in ("solid","priority","prism"):
        p=m.ROOT/name/"masks.json"
        r=m.read(p)
        if name!="solid":
            use(name)
        expected=s.key() if name!="solid" else None
        if ((name=="solid" and m.sha(p)!=m.read(PLAN)["original"])
             or (expected and r["key"]!=expected)
             or any(m.sha(path)!=h for path,h in r["maps"].items())):
            raise ValueError("Mask controls")
        out[name]=dict(id=m.sha(p),error=r["check"],passed=r["passed"])
        if r["passed"]:
            return out,name
    return out,None


def study():
    prev=m.DOC/"vector-eme-weakgrid30.json.gz"
    plan=m.read(RULE)
    for k,p in dict(worker=driver.__file__,readout=original.__file__,parent=PLAN,grid=prev,r32=original.OUT).items():
        if plan[k]!=m.sha(p):
            raise ValueError(k)
    out,chosen=maps()
    data=dict(masks=out,selected=chosen,plan=m.sha(PLAN),control=m.sha(RULE),review=m.sha(__file__),passed=False)
    if not chosen:
        return data
    s.admit()
    return compare(data,[controls(r) for r in s.R])


def controls(r):
    return r,s.stage(r),[s.drive(r,a,c,"verify") for a,c in s.PAIRS]


def compare(data,cases):
    from compare_third_meep_step import evaluate
    prev=m.DOC/"vector-eme-weakgrid30.json.gz"
    roots=[original.get(32),q.grid(48),q.grid(72)]
    prior=[json.loads(gzip.decompress(original.OUT.read_bytes()))["r32"],
           *json.loads(gzip.decompress(prev.read_bytes()))["levels"]]
    if any(d["local"]!=v["local"] for (_,d),v in zip(roots,prior,strict=True)):
        raise ValueError("Changed projector")
    sets=[]
    controls=[]
    tests=[]
    scores=[]
    modes=[]
    errors=[]
    for r,root,checks in cases:
        controls.extend(checks)
        view=evaluate(root,m.EME,root,root/"admit.json",m.MATCH)
        pair=view["third_channel"]
        sets.append(view)
        tests.append([original.compact(o) for o in pair])
        scores.append([q.score(a[2],pair) for a,_ in roots])
        errors.append([readout(root,row) for row in pair])
        modes.append([m.read(root/"probes"/f"w{w}-r{r}-span6.0"/"receipt.json")["candidates"][0]["real_n"]
                      for w in s.W])
    drift=[]
    for i in range(2):
        (x,y,u),(a,b,v)=[q.face(row,i) for row in sets]
        drift.append([abs(x-a),abs(abs(x)-abs(a))/abs(x),v-u,np.angle(b/y)])
    stable=bool(np.all(np.abs(drift)<=[.001,.25,.005,.08]))
    balance=all(o["passed"] for o in controls)
    model=all(v["pass_meep"] for row in scores for pair in row for v in pair)
    agree=bool(np.all(np.array(errors)<=[.001,.25]))
    data.update(box=controls,n=modes,drives=tests,r32_grid48_grid72=scores,drift=drift,reaction=errors,
                balanced=balance,compared=model,stable=stable,agree=agree,passed=balance and model and stable and agree)
    return data


def archive(row,p):
    blob=json.dumps(row,allow_nan=False,separators=(",",":")).encode()
    if p.exists():
        if gzip.decompress(p.read_bytes())!=blob:
            raise ValueError("Changed study")
    else:
        with p.open("xb") as f:
            f.write(gzip.compress(blob,mtime=0))
    print(blob.decode())


if __name__=="__main__":
    archive(study(),m.DOC/"vector-eme-weaksolid30.json.gz")
