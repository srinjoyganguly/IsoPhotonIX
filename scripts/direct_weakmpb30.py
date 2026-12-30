"""Standalone periodic MPB comparison. The second band is evaluated at band 1's k."""
import gzip
import json
import sys

import meep as mp
import numpy as np
from meep import mpb

from check_third_meep_source import external,joint
from measure_vector_step_meep import CLAD,CORE,FREQ
from scripts.review_weakcut30 import a,m,q,s,c

PLAN=m.DOC/"vector-eme-weakmpb30-plan.json"
ROOT=m.ROOT/"direct"
v=mp.Vector3


def solve(d=0):
    p=mp.EVEN_Y+mp.EVEN_Z if d else 0
    L=d or 1
    core=mp.Block(size=v(mp.inf,.46,.22),material=mp.Medium(epsilon=CORE))
    u=mpb.ModeSolver(geometry_lattice=mp.Lattice(size=v(0,L,L)),resolution=80 if d else 10,
        geometry=[core] if d else [],default_material=mp.Medium(epsilon=CLAD if d else 2.25),
        tolerance=1e-12,deterministic=True,mesh_size=3)
    k,=u.find_k(p,FREQ,1,1,v(1),1e-9,1.47*FREQ,1.42*FREQ,1.53*FREQ)
    u.num_bands=2
    u.k_points=[v(k)]
    u.run_parity(p,False)
    return u,k/FREQ


def case(old,new=False):
    _,_,d,n=old["case"]
    if not old["pitch_ok"]:
        raise ValueError("Pitch")
    key=dict(plan=m.sha(PLAN),script=m.sha(__file__),case=old["case"])
    rec=ROOT/f"{n}.json"
    raw=ROOT/f"{n}.npz"
    if new and not rec.exists():
        ROOT.mkdir(exist_ok=True)
        u,index=solve(d)
        eps=u.get_epsilon()
        values=[u.get_epsilon_point(v()),u.get_epsilon_point(v(0,.75))]
        def field(i,get):
            get(i,False)
            def at(y,z):
                p=u.get_field_point(v(0,y,z))
                return p.y,p.z
            return np.array([[at(y,z) for z in c.T] for y in c.T]).transpose(2,0,1)
        fields=[np.vstack([field(i,get) for get in (u.get_efield,u.get_hfield)]) for i in (1,2)]
        with raw.open("xb") as f:
            np.savez(f,fields=fields,epsilon=eps)
        m.save(rec,dict(key=key,data=m.sha(raw),eps=values,n=index,f=u.freqs[0],
                        velocity=u.compute_group_velocity_component(v(1))[0]))
    r=m.read(rec)
    if key!=r["key"] or m.sha(raw)!=r["data"]:
        raise ValueError("Archive")
    with np.load(raw) as data:
        if data["epsilon"].shape!=(n,n):
            raise ValueError("Grid")
        fields=np.array(list(map(joint,data["fields"])))
    refs=[[joint(f) for f in external(p,.46,c.T)] for p in (m.EME,s.z.REF)]
    z=abs(fields.conj()@np.swapaxes(refs,1,2))
    match=min(z[:,0,2])
    margin=min(z[:,0,2]-np.maximum(z[:,1,2],z[:,0,:2].max(axis=1)))
    delta=max(abs(np.array(r["eps"])-[CORE,CLAD]))
    ok=(delta<=1e-7 and match>=.95 and margin>=.05 and r["n"]>np.sqrt(CLAD)
        and abs(r["f"]/FREQ-1)<=1e-5 and r["velocity"]>0)
    return dict(id=m.sha(rec),n=r["n"],f=r["f"],v=r["velocity"],material=delta,match=match,
                margin=margin,change=r["n"]-old["index"],ok=bool(ok))


if __name__=="__main__":
    a.bind()
    paths=[m.DOC/f"vector-eme-weak{k}30.json.gz" for k in ("cut","pitch")]
    if m.read(PLAN)["pins"]!=list(map(m.sha,[mpb._mpb.__file__,mpb.solver.__file__,*paths])):
        raise ValueError("Pins")
    bulk=solve()[1]
    np.testing.assert_allclose(bulk,1.5,atol=1e-8,rtol=0)
    cut,pitch=[json.loads(gzip.decompress(p.read_bytes())) for p in paths]
    rows=pitch["rows"][:4]
    if sys.argv[1]=="review":
        out=list(map(case,rows))
        changes=[out[-1]["n"]-x for x in (out[-2]["n"],cut["reference"])]
        ok=all(x["ok"] for x in out) and max(map(abs,changes))<=8e-5
        q.v.archive(dict(plan=m.sha(PLAN),worker=m.sha(__file__),bulk=bulk,rows=out,deltas=changes,
                         passed=ok),m.DOC/"vector-eme-weakmpb30.json.gz")
    else:
        print(case(rows[int(sys.argv[1])],True))
