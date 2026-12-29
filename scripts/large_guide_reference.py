"""Independent single-thread CPU field reference for the registered larger guides."""
import argparse
import json
import math
import os
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
from scripts.check_meep_cuda_slab import digest

PLAN = Path("docs/verification/meep-large-protocol.json")


def reference(case, path):
    start = perf_counter()
    if os.getenv("CUDA_VISIBLE_DEVICES")!="" or len(os.sched_getaffinity(0))!=1:
        raise ValueError("Use one CPU and hide CUDA")
    import meep as mp
    if mp.__version__!="1.37.0" or mp.is_single_precision() or mp.count_processors()!=1:
        raise RuntimeError("Expected single-process PyMeep 1.37 double")
    path.mkdir()
    x,y,z = case["size"]
    r,p = case["resolution"],case["pml"]
    v = mp.Vector3
    def drive(t):
        return -math.cos(2*math.pi*t/1.55)*min(1.,max(0.,t/6.2))
    sim = mp.Simulation(backend="cpu",resolution=r,cell_size=v(x,y,z),Courant=.5,
        boundary_layers=[mp.PML(p)],geometry=[
            mp.Block(size=v(x,y,z/2-.25),center=v(z=-z/4-.125),material=mp.Medium(index=1.44)),
            mp.Block(size=v(x,.75,.5),material=mp.Medium(index=2))],
        sources=[mp.Source(mp.CustomSource(drive,start_time=0,center_frequency=1/1.55),
                           component=mp.Ey,center=v(-x/2+p+.5),size=v(0,.75,.5))])
    sim.init_sim()
    if sim.fields.backend_name()!="cpu":
        raise RuntimeError("CPU required")
    t = perf_counter()
    sim.run(until=60*.299792458)
    point = sim.get_field_point(mp.Ey,v())
    elapsed = perf_counter()-t
    if sim.timestep()!=case["steps"] or not np.isfinite(point) or sim.fields.dt!=.5/r:
        raise ValueError("Unexpected clock or field")
    vol = mp.Volume(center=v(),size=v(x,y,z))
    a = [sim.get_array(component=k,vol=vol) for k in (mp.Ex,mp.Ey,mp.Ez,mp.Dielectric)]
    if any(f.shape!=(x*r,y*r,z*r) or f.dtype!=np.float64 or not np.isfinite(f).all() for f in a):
        raise ValueError("Wrong native grid or precision")
    if case["name"]=="cube":
        for key,field in zip(("Ex","Ey","Ez","Dielectric"),a,strict=True):
            np.testing.assert_array_equal(field,np.load(Path("datasets/native-volume/scale/cpu")/(key+".npy")))
    coords = sim.get_array_metadata(vol=vol)[:3]
    for n,c in zip(case["size"],coords,strict=True):
        np.testing.assert_allclose(c,(np.arange(n*r)+.5)/r-n/2,atol=1e-12,rtol=0)
    fields = np.stack([f.T for f in a[:3]]).astype(np.float32)
    np.savez_compressed(path/"arrays.npz",fields=fields,field=fields[1],epsilon=a[-1].T.astype(np.float32),
                        x_um=coords[0],y_um=coords[1],z_um=coords[2])
    data = dict(case=case,device=sim.fields.backend_name(),steps=sim.timestep(),step_s=elapsed,
                wall_s=perf_counter()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                dt_fs=sim.fields.dt/.299792458,version=mp.__version__,worker=digest(Path(mp._meep.__file__)),
                driver=digest(Path(__file__)),protocol=digest(PLAN),arrays=digest(path/"arrays.npz"))
    with (path/"record.json").open("x") as stream:
        json.dump(data,stream,allow_nan=False)
    print(data,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("folder",type=Path)
    args=parser.parse_args()
    row,=[c for c in json.loads(PLAN.read_bytes())["cases"] if c["name"]==args.case]
    reference(row,args.folder)
