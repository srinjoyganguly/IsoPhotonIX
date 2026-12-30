"""Change the MPB resolution independently of the simulation mesh."""
import os
import sys

import numpy as np

from scripts.retry_weaksolid30 import m,s,use

PLAN=m.DOC/"vector-eme-weaksource30-plan.json"
OLD=m.DOC/"vector-eme-weaksolid30.json.gz"
ROOT=m.ROOT/"factorial"
T=np.arange(-50,51)/20


def bind():
    import meep as mp
    use("prism")
    cfg=m.read(PLAN)
    if (len(os.sched_getaffinity(0))!=1 or os.getenv("CUDA_VISIBLE_DEVICES")!="" or mp.count_processors()!=1
        or m.sha(mp._meep.__file__)!=m.read(m.PLAN)["native"] or mp.is_single_precision()
        or m.sha(OLD)!=cfg["receipt"] or m.sha(s.MASK)!=cfg["maps"]):
        raise ValueError("Parent")
    mp.verbosity(0)
    s.admit()


def case(r,h,w):
    if r not in s.R or h not in (64,80) or w not in s.W:
        raise ValueError("Case")
    path=ROOT/f"r{r}-e{h}-w{w}"
    key=dict(worker=m.sha(__file__),plan=m.sha(PLAN),maps=m.sha(s.MASK),settings=[r,h,w])
    return path,key


def solve(r,h,w):
    import meep as mp
    from check_third_meep_source import POLS
    from measure_open_vector_step_meep import faithful_stack
    from measure_vector_step_meep import CLAD,FREQ
    path,key=case(r,h,w)
    path.mkdir(parents=True)
    v=mp.Vector3
    sim=mp.Simulation(cell_size=v(6,6,6),resolution=r,Courant=.5,k_point=v(),
        symmetries=[mp.Mirror(mp.Y),mp.Mirror(mp.Z)],eps_averaging=True,
        default_material=mp.Medium(epsilon=CLAD),
        boundary_layers=[mp.PML(d,direction=i) for d,i in zip((.625,.5,.5),(mp.X,mp.Y,mp.Z))],
        **s.geometry(None,(w/1000,w/1000)))
    plane=mp.Volume(center=v(-1.875),size=v(0,5,5))
    fields=[]
    rows=[]
    try:
        sim.init_sim()
        eps,x,y,z,_=faithful_stack(sim)
        with np.load(s.stage(r)/(s.tag(w,w)+".npz")) as old:
            for k,u in zip("xyz",[x,y,z]):
                np.testing.assert_array_equal(old[k],u)
            err=np.max(abs(old["epsilon"]-eps))
            if not err<=1e-6:
                raise ValueError("Material")
        for b in (1,2):
            a=sim.get_eigenmode(FREQ,mp.X,plane,b,v(),parity=mp.EVEN_Y+mp.EVEN_Z,resolution=h,eigensolver_tol=1e-12)
            fields.append([[[a.amplitude(v(-1.875,t,u),c) for u in T] for t in T] for c in POLS])
            rows.append([a.k.x/FREQ,a.freq,a.group_velocity])
    finally:
        sim.reset_meep()
    p=path/"raw.npz"
    with p.open("xb") as f:
        np.savez(f,t=T,fields=fields)
    m.save(path/"case.json",dict(key=key,sha=m.sha(p),rows=rows,material=err))
    print(path,err,rows)


if __name__=="__main__":
    bind()
    solve(*map(int,sys.argv[1:]))
