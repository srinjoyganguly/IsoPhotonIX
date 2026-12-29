"""Independent matched removal of the bus of a small passive cavity."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

PLAN = Path("docs/verification/ring-decay-protocol.json")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def measure(root,r,bus):
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or len(os.sched_getaffinity(0))!=1:
        raise ValueError("Hide CUDA and use one core")
    import meep as mp
    if mp.__version__!="1.35.0" or mp.is_single_precision() or mp.count_processors()!=1:
        raise RuntimeError("Use CPU PyMeep 1.35.0 double")
    folder = root/f"r{r}-{'loaded' if bus else 'isolated'}"
    folder.mkdir()
    t0 = time.perf_counter()
    v = mp.Vector3
    hi,lo = mp.Medium(index=3.48),mp.Medium(index=1.44)
    geom = [mp.Cylinder(radius=1.5,height=.25,material=hi),mp.Cylinder(radius=1,height=.25,material=lo)]
    if bus:
        geom.append(mp.Block(center=v(0,-1.875),size=v(mp.inf,.5,.25),material=hi))
    north = v(0,1.25)
    drive = mp.GaussianSource(1/1.55,fwidth=.05,cutoff=4)
    sim = mp.Simulation(cell_size=v(5.5,6.5,3),resolution=r,default_material=lo,geometry=geom,
        boundary_layers=[mp.PML(.75)],Courant=.5,symmetries=[mp.Mirror(mp.X),mp.Mirror(mp.Z)],
        sources=[mp.Source(drive,component=mp.Ey,center=north)])
    sim.init_sim()
    stop = sim.fields.last_source_time()
    samples = []
    volume = mp.Volume(center=v(),size=v(4,5,1.5))
    def collect(s):
        t = s.meep_time()-stop
        if t<0:
            return
        sample = s.get_field_point
        samples.append([t,sample(mp.Ey,north).real,sample(mp.Ey,v(0,-1.25)).real,
                        sample(mp.Ex,v(1.25,0)).real,s.field_energy_in_box(volume)])
        if len(samples)%320==0:
            p = folder/"progress.npy"
            np.save(p,np.asarray(samples))
            p.replace(folder/"partial.npy")
    stride = round(.125/sim.fields.dt)
    if stride*sim.fields.dt!=.125:
        raise RuntimeError("Unexpected timestep")
    sim.run(mp.at_every(.125,collect),until_after_sources=160.25)
    a = np.array(samples)
    if not (np.isfinite(a).all() and a[-1,0]>=160 and np.all(a[:,4]>0) and np.allclose(np.diff(a[:,0]),.125)):
        raise ValueError("Invalid trace")
    raw = folder/"samples.npy"
    np.save(raw,a)
    rec = dict(mesh=r,bus=bus,cpu=sorted(os.sched_getaffinity(0)),elapsed=time.perf_counter()-t0,
               version=mp.__version__,library=sha(mp._meep.__file__),steps=sim.timestep(),source_end=stop,
               peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,script=sha(__file__),
               protocol=sha(PLAN),samples=sha(raw))
    with (folder/"run.json").open("x") as f:
        json.dump(rec,f,allow_nan=False)
    print(rec,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("mesh",type=int,choices=(16,20))
    p.add_argument("--bus",action="store_true")
    args = p.parse_args()
    measure(args.root,args.mesh,args.bus)
