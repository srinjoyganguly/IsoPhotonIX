"""Check signed power and independent layer and padding contrasts from saved fields."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import check_lossy_padding as run, check_lossy_thickness as more
from scripts.check_lossy_balance import aperture, digest
from scripts.reduce_lossy_target import K0, balanced, difference, identity, power_loss


def rates(e,h,eps,r,p):
    """Contract both curl operators before taking the real part, including wraparound."""
    d = (np.vdot(h[2],e[1])-np.vdot(h[1],e[2])).real
    loss = K0*(eps.imag*abs(e)**2).sum()/d
    null, edge = [], []
    for axis,a,b in ((1,2,0),(2,0,1)):
        u,v = e[[a,b]], h[[b,a]].copy()
        v[1] *= -1
        f = np.roll(u,-1,axis)-u
        g = v-np.roll(v,1,axis)
        def net(x,y):
            return (np.vdot(v,x)+np.vdot(u,y)).real*r/d
        def stretch(step):
            n = u.shape[axis]
            depth = 1+(abs(np.arange(n)-n/2+step)-n/2)/(r*p)
            return np.expand_dims(1+3j*depth.clip(0,1)**3,2-axis)
        null.append(net(f,g))
        edge.append(net(f/stretch(.5),g/stretch(0)) if p else 0.)
    return dict(power=d/(2*r*r),material=loss,stretch=edge,null=null,total=loss+sum(edge))


def sample(path,r,sha):
    if digest(path)!=sha:
        raise ValueError("Changed field archive.")
    with np.load(path) as f:
        e,h,eps=f["E"][0],f["H"][0],f["eps"]
        n=complex(f["beta"][0]/K0)
    start=(e.shape[1]-3*r)//2
    s=slice(start,start+3*r)
    return n,aperture(e[:,s,s],h[:,s,s],r),(e,h,eps)


def pair(root,r,i,refs):
    stages,fields,indices,scores=[],[],[],[]
    pins=json.loads(run.RULE.read_bytes())["pins"]
    for k in run.KS:
        name,guide,params=more.spec(r,i,k)
        path=root/name/"receipt.json"
        row=json.loads(path.read_bytes())
        mode,=row["modes"]
        if (row["inputs"]!=dict(section=guide,params=params) or row["actual_cpu_wall_s"]<=0
                or row["sources"]!={f:h for f,h in pins.items() if f.endswith("open_vector_modes.py")}):
            raise ValueError("Unexpected acquisition.")
        n,field,raw=sample(path.with_name("fields.npz"),r,row["array_sha256"])
        if (abs(n-complex(*mode["n_eff"]))>1e-12 or
                any(list(x.shape)!=[3,*params["grid"]] for x in raw)):
            raise ValueError("Different grid or propagation constant.")
        pad=(params["grid"][0]-3*r)//2
        tensor=np.pad(refs[r][3][len(fields)],((0,0),(pad,pad),(pad,pad)),mode="edge")
        x=rates(*raw,r,params["pml_um"])
        x["tensor_drift"]=float(abs(raw[2]-tensor).max())
        rate=2*K0*n.imag
        err=x["total"]-rate
        ok=(abs(x["power"]-1)<=1e-10 and abs(err)<=1e-10 and max(map(abs,x["null"]))<=1e-11
            and mode["residual"]<=1e-8 and (x["material"]>0 if k else x["material"]==0)
            and (i!=4 or k!=0 or abs(rate)<=1e-10))
        stages.append(dict(receipt=digest(path),**x,index=n.real,rate=rate,error=err,passed=bool(ok)))
        scores.extend(balanced(field,refs[j][1][len(fields)]) for j in (40,r))
        fields.append(field)
        indices.append(n)
    scores.append(balanced(*fields))
    valid=identity(scores)
    loss=power_loss(indices) if valid else None
    return (indices,fields,valid),dict(r=r,i=i,stages=stages,overlap=scores,identity=valid,
        increment=loss,material=difference(stages[1]["material"],loss,valid,.05))


def compare(a,b,mirror=False,edge=False):
    scores=[balanced(x,y) for x,y in zip(a[1],b[1],strict=True)]
    ok=a[2] and b[2] and identity(scores)
    tests=[difference(x.real,y.real,ok,1e-5 if mirror else .005)
           for x,y in zip(a[0],b[0],strict=True)]
    tests.append(difference(power_loss(a[0]),power_loss(b[0]),ok,.001 if mirror else .03))
    return dict(overlap=scores,tests=tests,
                decreases=abs(b[0][0].imag)<abs(a[0][0].imag) if edge and ok else None)


def audit(root,step,basis):
    more.check()
    jobs=[json.loads((root/f"start-{j}.json").read_bytes()) for j in range(2)]
    if any(q["source"]!=digest(Path(run.__file__)) or q["protocol"]!=digest(run.RULE) for q in jobs):
        raise ValueError("Different worker.")
    refs,cases,data,tests={},{},[],{}
    old=run.RULE.with_name("vector-lossy-balance.json.gz")
    for r,row in zip(run.MESH,json.loads(gzip.decompress(old.read_bytes()))["cases"]):
        folder=basis if r==40 else step/"fine-shared-tensor/native"
        a,b,vectors=zip(*(sample(folder/f"r{r}-w3.0-p0.4-k{k}"/"fields.npz",r,v["fields_sha256"])
                  for k,v in zip(run.KS,row["stages"],strict=True)),strict=True)
        refs[r]=(a,b,row["identity"],[eps for _,_,eps in vectors])
    for r,i in [*run.RUNS,*more.RUNS]:
        cases[r,i],row=pair(root,r,i,refs)
        data.append(row)
    for r in run.MESH:
        for i,j in ((0,1),(2,3),(0,2),(1,3)):
            tests[f"{r}-{i}-{j}"]=compare(cases[r,i],cases[r,j],edge=True)
        tests[f"full-{r}-0"]=compare(cases[r,0],refs[r],True)
    tests["full-40-3"]=compare(cases[40,3],cases[40,5],True)
    for r,i,j in ((40,1,6),(40,6,7),(40,3,8),(40,6,8),(56,1,6)):
        tests[f"{r}-{i}-{j}"]=compare(cases[r,i],cases[r,j],edge=True)
    for i in (0,1,2,3,4,6):
        tests[f"mesh-{i}"]=compare(cases[40,i],cases[56,i])
    return dict(jobs=jobs,extended=[digest(more.RULE),digest(Path(more.__file__))],
                source=digest(Path(__file__)),cases=data,tests=tests)


def encode(obj):
    return gzip.compress(json.dumps(obj,allow_nan=False,separators=(",",":")).encode(),mtime=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","step","basis","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    data=audit(a.root,a.step,a.basis)
    path=a.root/"full.json.gz"
    raw=encode(data)
    if not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    if raw!=path.read_bytes():
        raise ValueError("Changed replay.")
    data.update(full=digest(path),arms_um=(*run.ARMS,run.ARMS[3],*more.EXTRA),
                order="span, thickness. Arm 5 repeats 3 unsymmetrised. Rates per um, k=0 then .001. Tests index pair then loss. 8 significant digits after gates.")
    data["max_tensor_drift"]=max(s["tensor_drift"] for c in data["cases"] for s in c["stages"])
    for case in data["cases"]:
        for stage in case["stages"]:
            del stage["tensor_drift"],stage["receipt"],stage["null"],stage["total"],stage["power"]
    def view(x):
        if isinstance(x,dict):
            return {k:view(v) for k,v in x.items()}
        if isinstance(x,list):
            return [view(v) for v in x]
        return float(f"{x:.8g}") if isinstance(x,float) else x
    with a.output.open("xb") as out:
        out.write(encode(view(data)))
