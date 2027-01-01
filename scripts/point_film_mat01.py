"""Check an exact reference plane using a finite Ex DFT span and raw Yee samples."""
import json
from pathlib import Path
import sys

import numpy as np

from scripts import shift_film_mat01 as s
m,f = s.m,s.f
PLAN = m.p.PLAN.with_name("point-film-mat01-plan.json")
PIN = "afcec320bc28fab4ba3bb4c538f2208a807c6f788b02d07a8001777273baa7a0"
CASES = [(r,0) for r in (319,320,435,441,443)]+[(r,j) for r in (441,443) for j in (1,2)]


def key(r,j):
    if (r,j) not in CASES or f.sha(PLAN)!=PIN:
        raise ValueError("Unregistered case")
    doc = json.loads(PLAN.read_bytes())
    if f.sha(m.__file__)!=doc["centred"] or f.sha(s.__file__)!=doc["shift"]:
        raise ValueError("Previous simulations changed")
    return dict(r=r,j=j,plan=PIN,script=f.sha(__file__),library=f.LIBRARY)


def stage(r,j,material,incident):
    import meep as mp
    v = mp.Vector3
    from functools import lru_cache
    @lru_cache(16)
    def medium(fill):
        if not fill:
            return mp.air
        poles = [mp.LorentzianSusceptibility(frequency=p["resonance_per_um"],gamma=p["gamma_per_um"],
                 sigma=fill*p["delta_epsilon"]) for p in material["poles"]]
        return mp.Medium(epsilon=1+fill*(material["epsilon_inf"]-1),E_susceptibilities=poles)
    def profile(point):
        return medium(min(1.,max(0.,.112*r+.5-abs(point.z*r-s.PLACEMENT[j]))))
    cfg = {} if incident is None else dict(default_material=profile,extra_materials=[medium(1.)],
                                           eps_averaging=False)
    lo,hi = 1/.83784,1/.74251
    c,width = (lo+hi)/2,hi-lo
    src = mp.Source(mp.GaussianSource(c,fwidth=2*width,cutoff=6),mp.Ex,center=v(z=-2.25))
    sim = mp.Simulation(dimensions=1,resolution=r,Courant=.5,cell_size=v(z=8),
                        boundary_layers=[mp.PML(1)],sources=[src],**cfg)
    try:
        planes = [v(z=-1.5),v(z=1.5)]
        monitors = [[sim.add_dft_fields([mp.Ex],c,width,9,center=x,size=v(z=d/r),
                                        yee_grid=d==1,decimation_factor=1) for x in planes]
                    for d in ((0,2,1) if r%2 else (0,2))]
        powers = [sim.add_flux(c,width,9,mp.FluxRegion(center=x,direction=mp.Z),decimation_factor=1)
                  for x in planes]
        if incident is not None:
            sim.load_minus_flux_data(powers[0],incident)
        def sample():
            out = {}
            for name,group in zip(("point","span","yee"),monitors):
                out[name] = np.array([[np.asarray(sim.get_dft_array(q,mp.Ex,i)).reshape(-1)
                                     for i in range(8,-1,-1)] for q in group])
            return out
        sim.run(until_after_sources=240*.299792458)
        early = sample()
        sim.run(until=240*.299792458)
        late = sample()
        if sim.fields.dt!=.5/r:
            raise ValueError("Clock")
        data = {k:np.stack([early[k],late[k]]) for k in late}
        data.update(z=np.array([sim.get_array_metadata(dft_cell=g)[2] for g in monitors[1]]),
                    power=np.array([mp.get_fluxes(q) for q in powers])[:,::-1],steps=sim.timestep())
        return data,sim.get_flux_data(powers[0]) if incident is None else None
    finally:
        sim.reset_meep()


def acquire(root,r,j):
    f.preflight()
    stamp = key(r,j)
    material = m.inputs(root/"refinement",45)[0]["material"]
    path = root/"monitor"/f"r{r}-{j}"
    path.mkdir()
    ref,flux = stage(r,j,material,None)
    device,_ = stage(r,j,material,flux)
    raw = path/"traces.npz"
    np.savez(raw,**{k:np.array([ref[k],device[k]]) for k in device})
    f.write(path/"run.json",dict(stamp,sha=f.sha(raw)))
    print(r,j,ref["steps"],ref["z"],abs(ref["point"]).max(),abs(ref["span"]).max())


if __name__=="__main__":
    acquire(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
