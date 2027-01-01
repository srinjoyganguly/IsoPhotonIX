"""Measure vacuum plane registration over every integer film resolution."""
import json
from pathlib import Path
import sys

import numpy as np
from scripts import point_film_mat01 as p
PLAN = p.PLAN.with_name("point-film-mat01-domain.json")
PIN = "49d5292485280d80cea39814c2e4b8546eabc8c32ffa18e063bc07b2a526b1f0"


def probe(mp,r):
    v = mp.Vector3
    src = mp.Source(mp.GaussianSource(.97,fwidth=.5,cutoff=5),mp.Ex,center=v(z=-2.25))
    sim = mp.Simulation(cell_size=v(z=8),dimensions=1,resolution=r,boundary_layers=[mp.PML(1)],
                        sources=[src])
    locations = [v(z=plane) for plane in (-1.5,1.5)]
    pt,span = [[sim.add_dft_fields([mp.Ex],.97,0,1,center=c,size=v(z=d/r),decimation_factor=1)
                for c in locations] for d in (0,2)]
    live = np.zeros((56*r,2),complex)
    last = 0

    def collect(s):
        nonlocal last
        n = s.timestep()
        if n!=last:
            if n!=last+1:
                raise ValueError("Missing field")
            live[n-1] = [s.get_field_point(mp.Ex,c) for c in locations]
            last = n

    try:
        sim.run(collect,until=28.)
        if last!=len(live) or sim.fields.dt!=.5/r:
            raise ValueError("Clock")
        integral = np.exp(1j*np.pi*.97*np.arange(1,last+1)/r)@live/(2*r*np.sqrt(2*np.pi))
        out = []
        for j,(x,y) in enumerate(zip(pt,span)):
            plane = locations[j].z
            def get(m):
                return np.asarray(sim.get_dft_array(m,mp.Ex,0)).ravel()
            a,b = get(x),get(y)
            z = sim.get_array_metadata(dft_cell=y)[2]
            if a.shape!=(1,) or len(z)!=len(b) or len(b)%2!=r%2:
                raise ValueError("Sample count")
            if r%2 and abs(z[len(z)//2]-plane)>1e-12:
                raise ValueError("Coordinate")
            mid = (b[len(b)//2]+b[(len(b)-1)//2])/2
            out.append([r,plane,len(b),integral[j],a[0],mid])
        return out
    finally:
        sim.reset_meep()


def summary(rows):
    r = rows[:,0].real.astype(int)
    direct,point,span = rows[:,3:].T
    if not np.isfinite(rows).all() or not np.all(abs(direct)>0):
        raise ValueError("Bad live samples")
    for parity in (0,1):
        mask = r%2==parity
        print("resolution parity",parity,"planes",int(mask.sum()))
        for name,value in (("point",point),("span centre",span)):
            err = abs((value/direct-1)[mask])
            print(name,"zero",int((value[mask]==0).sum()),"within",int((err<=1e-10).sum()),"worst",err.max())


if __name__=="__main__":
    p.f.preflight()
    import meep as mp
    mp.verbosity(0)
    if p.f.sha(PLAN)!=PIN:
        raise ValueError("Protocol")
    root = Path(sys.argv[1])
    rows = []
    for r in range(16,321):
        rows.extend(probe(mp,r))
        if r%25==0:
            print("completed",r,flush=True)
    file = root/"domain.npy"
    with file.open("xb") as out:
        np.save(out,np.array(rows))
    p.f.write(root/"domain.json",dict(sha=p.f.sha(file),plan=PIN,script=p.f.sha(__file__)))
    summary(np.array(rows))
