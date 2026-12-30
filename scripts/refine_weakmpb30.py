"""Change only the analytic MPB resolution and aperture. Checkpoint the root."""
import gzip
import sys
import json
from unittest.mock import patch
import numpy as np

from scripts import direct_weakmpb30 as b
from scripts.direct_weakmpb30 import m,s,a,c,mpb,CORE,CLAD,FREQ,v,joint,external

PLAN=m.DOC/"vector-eme-weakmpb30-fine.json"
OLD=m.DOC/"vector-eme-weakmpb30.json.gz"


def one(h,d,new=False):
    key=dict(h=h,d=d,plan=m.sha(PLAN),worker=m.sha(__file__))
    k,raw,rec=[b.ROOT/f"{h}-{d}.{tag}" for tag in ("root","npz","json")]
    factory=mpb.ModeSolver
    def solver(**kw):
        u=factory(**dict(kw,resolution=h))
        find=u.find_k
        def root(*args):
            if not k.exists():
                m.save(k,dict(key=key,K=list(find(*args))))
            if m.read(k)["key"]!=key:
                raise ValueError("Root")
            return m.read(k)["K"]
        u.find_k=root
        return u
    if new and not rec.exists():
        with patch.object(mpb,"ModeSolver",solver):
            u,n=b.solve(d)
        e=u.get_epsilon()
        delta=max(abs(u.get_epsilon_point(p)-z) for p,z in ((v(),CORE),(v(0,.75),CLAD)))
        def get(i,f):
            f(i,False)
            def at(y,z):
                p=u.get_field_point(v(0,y,z))
                return p.y,p.z
            return np.array([[at(y,z) for z in c.T] for y in c.T]).transpose(2,0,1)
        fields=[np.vstack([get(i,f) for f in (u.get_efield,u.get_hfield)]) for i in (1,2)]
        with raw.open("xb") as f:
            np.savez(f,epsilon=e,fields=fields)
        m.save(rec,dict(key=key,root=m.sha(k),data=m.sha(raw),delta=delta,n=n,f=u.freqs[0],
                        v=u.compute_group_velocity_component(v(1))[0]))
    r=m.read(rec)
    if (r["key"]!=key or r["data"]!=m.sha(raw) or r["root"]!=m.sha(k)
        or r["n"]!=m.read(k)["K"][0]/FREQ):
        raise ValueError("Changed case")
    with np.load(raw) as f:
        if f["epsilon"].shape!=(h*d,h*d):
            raise ValueError("Grid")
        fields=np.array(list(map(joint,f["fields"])))
    refs=[[joint(f) for f in external(p,.46,c.T)] for p in (m.EME,s.z.REF)]
    z=abs(fields.conj()@np.swapaxes(refs,1,2))
    match=min(z[:,0,2])
    margin=min(z[:,0,2]-np.maximum(z[:,0,:2].max(axis=1),z[:,1,2]))
    good=r["delta"]<=1e-7 and r["n"]>np.sqrt(CLAD) and abs(r["f"]/FREQ-1)<=1e-5 and r["v"]>0
    return dict(id=m.sha(rec),match=match,margin=margin,ok=bool(good and match>=.95 and margin>=.05),
                **{k:r[k] for k in ("delta","n","f","v")})


if __name__=="__main__":
    a.bind()
    cut,pitch=[m.DOC/f"vector-eme-weak{k}30.json.gz" for k in ("cut","pitch")]
    if (m.read(PLAN)["worker"]!=m.sha(b.__file__) or m.read(PLAN)["prior"]!=m.sha(OLD)
        or m.read(b.PLAN)["pins"]!=list(map(m.sha,[mpb._mpb.__file__,mpb.solver.__file__,cut,pitch]))):
        raise ValueError("Pins")
    np.testing.assert_allclose(b.solve()[1],1.5,atol=1e-8,rtol=0)
    def load(p):
        return json.loads(gzip.decompress(p.read_bytes()))
    def path(h):
        return m.DOC/f"vector-eme-weakmpb30-{h}.json.gz"
    h=int(sys.argv[1])
    if h!=120 and (h!=160 or load(path(120))["passed"]):
        raise ValueError("Resolution")
    x=one(h,8,sys.argv[2]=="8")
    if sys.argv[2]=="8":
        print(x)
    else:
        y=one(h,10,sys.argv[2]=="10")
        shifts=[y["n"]-x["n"],y["n"]-load(cut)["reference"]]
        b.q.v.archive(dict(plan=m.sha(PLAN),worker=m.sha(__file__),rows=[x,y],deltas=shifts,
            at8=x["n"]-load(OLD)["rows"][-1]["n"],
            passed=x["ok"] and y["ok"] and max(map(abs,shifts))<=8e-5),path(h))
