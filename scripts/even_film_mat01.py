"""Resolve the finite-window residual between live Ex and twice-centred even DFTs."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scripts import domain_film_mat01 as d
from scripts import time_film_mat01 as t
p,f = d.p,d.p.f
PLAN = p.PLAN.with_name("point-film-mat01-endpoints.json")
PIN = "32b8b85be8c2d1c3d2a4a3824ca40e63dfdc9a130af67de070b4ef9746752043"


def pins(folder):
    info = json.loads(PLAN.read_bytes())
    prior = p.PLAN.with_name("point-film-mat01-even.json")
    stamp = dict(domain=f.sha(folder/"domain.npy"),even=f.sha(prior),worker=f.sha(d.__file__))
    if (f.sha(PLAN)!=PIN or any(info[k]!=v for k,v in stamp.items())
            or f.sha(t.__file__)!=json.loads(prior.read_bytes())["time_worker"]):
        raise ValueError("Acquisition contract")
    return stamp


def pair(sim,mp):
    return np.array([sim.get_field_point(mp.Ex,mp.Vector3(z=z)) for z in (-1.5,1.5)])


def endpoints(mp,domain):
    result = []
    for r in range(16,321,2):
        frames = []

        def early(sim):
            if sim.timestep() in (0,1):
                frames.append(pair(sim,mp))

        class Edges(mp.Simulation):
            def run(self,*args,**kw):
                super().run(*args,early,**kw)

            def reset_meep(self):
                frames.append(pair(self,mp))
                self.fields.step()
                if self.timestep()!=56*r+1:
                    raise ValueError("Extra step")
                frames.append(pair(self,mp))
                super().reset_meep()

        with patch.object(mp,"Simulation",Edges):
            rows = d.probe(mp,r)
        np.testing.assert_array_equal(rows,domain[domain[:,0]==r])
        if len(frames)!=4 or np.any(frames[:2]):
            raise ValueError("Initial conditions")
        result.extend(np.array(frames).T)
    return np.array(result)


def device(mp,root):
    settings,guide = t.m.inputs(root/"refinement",45)
    stages = []
    for stage in range(2):
        samples,windows = [],[]

        def tick(sim):
            n = sim.timestep()
            if n!=len(samples):
                if n!=len(samples)+1:
                    raise ValueError("Time sequence")
                samples.append(pair(sim,mp))

        class Observer(mp.Simulation):
            def run(self,**kw):
                super().run(tick,**kw)
                if len(samples)!=self.timestep():
                    raise ValueError("Last Ex")
                a = 2j*np.pi*self.fields.dt/guide["wave"]
                freq = np.exp(a[:,None]*np.arange(1,len(samples)+1))
                windows.append((freq@np.asarray(samples)).T*self.fields.dt/np.sqrt(2*np.pi))

        with patch.object(mp,"Simulation",Observer):
            raw,flux = p.stage(320,0,settings["material"],flux if stage else None)
        stages.append(dict(raw,direct=np.array(windows)))
    with np.load(root/"monitor/r320-0/traces.npz") as old:
        for key in old.files:
            np.testing.assert_array_equal([s[key] for s in stages],old[key])
    return np.stack([s["direct"] for s in stages])


def acquire(root):
    f.preflight()
    import meep as mp
    mp.verbosity(0)
    folder = root/"monitor"
    stamp = pins(folder)
    data = np.load(folder/"domain.npy")
    path = folder/"even-control.npz"
    if path.exists():
        raise FileExistsError(path)
    direct = device(mp,root)
    print("Film complete",flush=True)
    ends = endpoints(mp,data)
    with path.open("xb") as stream:
        np.savez(stream,ends=ends,direct=direct)
    f.write(folder/"even-control.json",dict(stamp,sha=f.sha(path),plan=PIN,script=f.sha(__file__)))


if __name__=="__main__":
    acquire(Path(sys.argv[1]))
