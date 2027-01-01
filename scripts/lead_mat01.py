"""Dispersion and transverse profiles of the two electric reflection symmetries."""
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
from scripts import review_aperture_mat01 as q

a, f = q.a, q.f
PLAN = a.PLAN.with_name("parity-mat01-plan.json")
PIN = "e62fc8c7c0f27ffce617b4f2a5a185b043e9bff0dd0d680ea47fb1a1855e315d"
FREQ = (.64,.61,.67)
CASES = [(r,outer,odd,freq) for r in (24,32) for outer in (1,2,4)
         for odd in (0,1) for freq in FREQ]
D = np.array([1,-1,-1,1])[:,None,None]


def registration():
    if f.sha(PLAN)!=PIN:
        raise ValueError("Plan changed")
    doc = json.loads(PLAN.read_bytes())
    if f.sha(q.__file__)!=doc["review"]:
        raise ValueError("Review changed")
    return dict(plan=PIN,solver=f.sha(__file__),mpb=doc["mpb"])


def mode(r, outer, odd, freq, y, z):
    import meep as mp
    from meep import mpb
    v = mp.Vector3
    width,height = (1.25*outer,1.5*outer) if outer else (1.,1.)
    count = 2*r
    size = v(0,width,height)
    shape = (int(width*count),int(height*count))
    core = mp.Block(size=v(mp.inf,.5,.25),material=mp.Medium(index=3.48))
    solver = mpb.ModeSolver(geometry_lattice=mp.Lattice(size=size),resolution=count,
            geometry=[core] if outer else [],default_material=mp.Medium(index=1.44),
            num_bands=1,tolerance=1e-12,deterministic=True,mesh_size=5)
    parity = mp.EVEN_Z+(mp.EVEN_Y if odd else mp.ODD_Y)
    n0 = 1.6 if odd or not outer else 2.5
    k, = solver.find_k(parity,freq,1,1,v(1),1e-10,n0*freq,1.1*freq,3.5*freq)
    solver.k_points = [v(k)]
    solver.run_parity(parity,False)
    velocity = solver.compute_group_velocity_component(v(1))[0]
    centre = solver.get_epsilon_point(v())
    edge = solver.get_epsilon_point(v(0,.5,0))
    np.testing.assert_allclose([centre,edge],[(3.48 if outer else 1.44)**2,1.44**2],
                               atol=1e-8,rtol=0)
    def sample(get):
        data = np.asarray(get(1,False)).reshape(*shape,3)
        squared = np.sum(abs(data)**2,axis=2)
        rim = (abs(np.arange(shape[0])[:,None]/shape[0]-.5)>=.45) | (
                abs(np.arange(shape[1])[None,:]/shape[1]-.5)>=.45)
        def at(u,w):
            p = solver.get_field_point(v(0,u,w))
            return p.y,p.z
        values = np.array([[at(u,w) for w in z] for u in y])
        return values.transpose(2,0,1),squared[rim].sum()/squared.sum()
    e,rim = sample(solver.get_efield)
    h,_ = sample(solver.get_hfield)
    fields = np.vstack((e,h))
    anchor = fields[0].ravel()[np.argmax(abs(fields[0]))]
    if not anchor:
        raise ArithmeticError("Zero phase anchor")
    fields *= abs(anchor)/anchor
    return fields,np.array([k/freq,velocity,solver.freqs[0],rim])


def acquire(root,i):
    from meep import mpb
    stamp = registration()
    if stamp["mpb"]!=[f.sha(mpb._mpb.__file__),f.sha(mpb.solver.__file__)]:
        raise ValueError("MPB changed")
    f.preflight()
    t0 = time.monotonic()
    case = CASES[i] if i>=0 else (8,0,0,.64)
    path = root/f"lead{i}"
    path.mkdir()
    if i<0:
        y,z = np.linspace(-.4,.4,7),np.linspace(-.4,.4,9)
    else:
        load(root,-1)
        grid,_,_ = q.basis(root,case[0])
        y,z = grid[0]-a.Y,grid[1]
    value,info = mode(*case,y,z)
    if not np.isfinite(value).all() or not np.isfinite(info).all():
        raise ArithmeticError("Nonfinite mode")
    if i<0 and abs(info[0]-1.44)>1e-7:
        raise ArithmeticError("Homogeneous reference")
    digest = a.save(path/"raw.npz",y=y,z=z,fields=value,info=info)
    stamp.update(case=case,sha=digest,cpu=sorted(os.sched_getaffinity(0)),
                 seconds=time.monotonic()-t0,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    f.write(path/"run.json",stamp)
    print(i,case,info.tolist(),stamp["seconds"],stamp["peak_kib"],flush=True)


def load(root,i):
    path = root/f"lead{i}"
    p = path/"raw.npz"
    case = CASES[i] if i>=0 else (8,0,0,.64)
    receipt = json.loads((path/"run.json").read_bytes())
    key = dict(registration(),case=list(case),sha=f.sha(p))
    if any(receipt[k]!=v for k,v in key.items()) or len(receipt["cpu"])!=1:
        raise ValueError("Modified mode")
    with np.load(p) as trial:
        y,z,u,info = (trial[k] for k in ("y","z","fields","info"))
    if i<0 and abs(info[0]-1.44)>1e-7:
        raise ValueError("Invalid uniform control")
    return y,z,u,info,key["sha"]


if __name__=="__main__":
    acquire(Path(sys.argv[1]),int(sys.argv[2]))
