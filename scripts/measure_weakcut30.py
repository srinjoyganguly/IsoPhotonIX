"""Separate the MPB aperture from the Meep simulation cell and two spatial grids."""
import sys

import numpy as np

from scripts import review_weaksource30 as q
from scripts.review_weaksource30 import m,s,c

PLAN=m.DOC/"vector-eme-weakcut30-plan.json"
OLD=m.DOC/"vector-eme-weaksource30.json.gz"
GRID=m.DOC/"vector-eme-weakgrid30.json.gz"
H=(64,80,160)
D=(5,6.5,8)


def bind():
    if m.read(PLAN)["pins"]!=list(map(m.sha,(c.__file__,q.__file__,OLD,GRID))):
        raise ValueError("Inputs")
    c.bind()


def sample(r,h,d,b,acquire=False):
    import meep as mp
    from check_third_meep_source import POLS
    from measure_open_vector_step_meep import faithful_stack
    from measure_vector_step_meep import CLAD,FREQ
    if r not in s.R or h not in H or d not in D or b not in (1,2):
        raise ValueError("Setting")
    root=m.ROOT/"cut"
    p=root/f"{r}-{h}-{d:g}-{b}.npz"
    mark=p.with_suffix(".json")
    stamp=dict(r=r,h=h,d=d,b=b,plan=m.sha(PLAN),worker=m.sha(__file__))
    t=np.arange(-10*d,10*d+1)/20
    if acquire and not mark.exists():
        root.mkdir(exist_ok=True)
        if p.exists():
            raise FileExistsError(p)
        v=mp.Vector3
        sim=mp.Simulation(cell_size=v(6,9,9),resolution=r,Courant=.5,k_point=v(),
            symmetries=[mp.Mirror(mp.Y),mp.Mirror(mp.Z)],eps_averaging=True,
            default_material=mp.Medium(epsilon=CLAD),
            boundary_layers=[mp.PML(z,direction=i) for z,i in zip((.625,.5,.5),(mp.X,mp.Y,mp.Z))],
            **s.geometry(None,(.46,.46)))
        plane=mp.Volume(center=v(-1.875),size=v(0,d,d))
        try:
            sim.init_sim()
            u=faithful_stack(sim)
            with np.load(s.stage(r)/"THIRD-460-460.npz") as f:
                for j,z in zip("xyz",u[1:4]):
                    np.testing.assert_allclose(z,f[j],rtol=0,atol=1e-12)
                err=np.max(abs(u[0]-f["epsilon"]))
            if not err<=1e-6:
                raise ValueError("Material")
            a=sim.get_eigenmode(FREQ,mp.X,plane,b,v(),parity=mp.EVEN_Y+mp.EVEN_Z,resolution=h,eigensolver_tol=1e-12)
            field=[[[a.amplitude(v(-1.875,x,y),k) for y in t] for x in t] for k in POLS]
            row=[a.k.x/FREQ,a.freq,a.group_velocity]
        finally:
            sim.reset_meep()
        with p.open("xb") as f:
            np.savez(f,t=t,field=field)
        m.save(mark,dict(key=stamp,row=row,error=err,sha=m.sha(p)))
        print(p,err,row,flush=True)
    out=m.read(mark)
    if out["sha"]!=m.sha(p) or out["key"]!=stamp or not out["error"]<=1e-6:
        raise ValueError("Changed probe")
    with np.load(p) as f:
        np.testing.assert_array_equal(t,f["t"])
        return m.sha(mark),out["row"],f["field"]


if __name__=="__main__":
    bind()
    r,h,d=sys.argv[1:]
    for b in (1,2):
        sample(int(r),int(h),float(d),b,True)
