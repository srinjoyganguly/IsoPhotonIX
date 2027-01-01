"""Integrate the two physical Ex planes directly in time, without using DFT monitor internals."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from scripts import point_film_mat01 as p
m,f = p.m,p.f
PLAN = p.PLAN.with_name("point-film-mat01-time.json")
PIN = "4d778585cb6cd7d007202e971d92a173b729105e7b94f97792b8da82ffda3439"
CASES = [(149,0)]+[(r,j) for r,j in p.CASES if r%2]


def key(r,j):
    if (r,j) not in CASES or f.sha(PLAN)!=PIN or f.sha(p.__file__)!=json.loads(PLAN.read_bytes())["worker"]:
        raise ValueError("Unregistered run")
    return dict(p.key(319,0),r=r,j=j,supplement=PIN,integrator=f.sha(__file__))


def acquire(root,r,j):
    f.preflight()
    stamp = key(r,j)
    import meep as mp
    material = m.inputs(root/"refinement",45)[0]["material"]
    path = root/"monitor"/f"time{r}-{j}"
    path.mkdir()
    planes = [mp.Vector3(z=z) for z in (-1.5,1.5)]
    dt = .5/r
    angle = 2j*np.pi*dt*np.linspace(1/.83784,1/.74251,9)[::-1]
    data = []
    for incoming in (False,True):
        last = 0
        total = np.zeros((2,9),complex)
        windows = []

        def integrate(sim):
            nonlocal last
            step = sim.timestep()
            if step==last:
                return
            if step!=last+1:
                raise ValueError("Skipped time sample")
            field = np.array([sim.get_field_point(mp.Ex,v) for v in planes])
            total[:] += field[:,None]*np.exp(angle*step)
            last = step

        class Live(mp.Simulation):
            def run(self,**kwargs):
                super().run(integrate,**kwargs)
                if last!=self.timestep():
                    raise ValueError("Incomplete integral")
                windows.append(total*dt/np.sqrt(2*np.pi))

        with patch.object(mp,"Simulation",Live):
            raw,flux = p.stage(r,j,material,flux if incoming else None)
        data.append(dict(raw,integral=np.stack(windows)))

    output = {k:np.stack([row[k] for row in data]) for k in raw}
    live = np.stack([row["integral"] for row in data])
    raw = path/"live.npz"
    np.savez(raw,**output,integral=live)
    f.write(path/"run.json",dict(stamp,sha=f.sha(raw)))
    centre = output["span"][...,output["span"].shape[-1]//2]
    print(r,j,output["steps"],abs(live-centre).max()/abs(centre).max(),flush=True)


if __name__=="__main__":
    for args in CASES:
        acquire(Path(sys.argv[1]),*args)
