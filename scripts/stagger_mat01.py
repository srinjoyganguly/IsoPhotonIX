"""Measure field staggering and fractional dual-cell interfaces on the same film."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

from scripts import temperature_mat01 as t, flux_si30 as f

PLAN = t.PLAN.with_name("stagger-mat01-protocol.json")
PIN = "0a1272bbd6ee5d5d87c2ecb6fe3552093ec0665091908b6454a2c0a7f7aae2db"
PHASE = (None,0,.25,.5)


def geometry(m,r,phase):
    import meep as mp
    from backend.adapters.meep_causal_film import film_fill
    if m is None:
        return {}
    @lru_cache(16)
    def medium(fill,bg):
        p = [mp.LorentzianSusceptibility(frequency=x["resonance_per_um"],gamma=x["gamma_per_um"],
                                         sigma=x["delta_epsilon"]*fill) for x in m["poles"]]
        return mp.Medium(epsilon=m["epsilon_inf"]*fill+(1-fill)*bg,E_susceptibilities=p)
    v,h = mp.Vector3,t.THICKNESS
    layer,base = medium(1,1),mp.Medium(index=t.NS)
    if phase is None:
        return dict(geometry=[mp.Block(center=v(z=h/2),size=v(mp.inf,mp.inf,h),material=layer),
                    mp.Block(center=v(z=(h+3)/2),size=v(mp.inf,mp.inf,3-h),material=base)])
    def assign(point):
        u = point.z-h/2-phase/r
        a = round(film_fill(u,h,1/r),12)
        if not a:
            return mp.air if u<0 else base
        return layer if a==1 else medium(a,1 if u<0 else t.NS**2)
    return dict(default_material=assign,extra_materials=[layer],eps_averaging=False)


def run(freq,r,m,phase,reference):
    import meep as mp
    v = mp.Vector3
    src = mp.Source(mp.GaussianSource(1.27,fwidth=.25,cutoff=6),mp.Ex,center=v(z=-1.5))
    sim = mp.Simulation(cell_size=v(z=6),dimensions=1,boundary_layers=[mp.PML(1)],sources=[src],
                        resolution=r,Courant=.5,**geometry(m,r,phase))
    try:
        p = [sim.add_flux(freq,mp.FluxRegion(center=v(z=i),direction=mp.Z),decimation_factor=1)
             for i in (-1,1)]
        fields = [sim.add_dft_fields([mp.Ex],freq,center=v(z=i),size=v(z=yee/r),
                  yee_grid=yee,decimation_factor=1) for yee in (False,True) for i in (-1,1)]
        def sample():
            return np.array([[np.asarray(sim.get_dft_array(q,mp.Ex,i)).reshape(1 if j<2 else 3)[j//2]
                              for i in range(len(freq))] for j,q in enumerate(fields)])
        if reference is not None:
            sim.load_minus_flux_data(p[0],reference)
        sim.run(until_after_sources=40)
        early = sample()
        sim.run(until=40)
        np.testing.assert_array_equal(mp.get_flux_freqs(p[0]),freq)
        if sim.timestep()!=256*r or sim.fields.dt!=.5/r:
            raise ValueError("Changed clock")
        return np.vstack([[mp.get_fluxes(q) for q in p],sample(),early]), (
            sim.get_flux_data(p[0]) if m is None else None)
    finally:
        sim.reset_meep()


def collect(root,r):
    import meep as mp
    stamp = f.preflight()
    mp.verbosity(0)
    file = root/"temperature-freeze.json"
    if f.sha(file)!=t.FROZEN or f.sha(PLAN)!=PIN or r not in (250,500):
        raise ValueError("Unregistered run")
    d = t.json.loads(file.read_bytes())
    path = root/f"stagger{r}"
    path.mkdir()
    parts = {}
    freq = 1/np.array(d["wave"])
    reference = None
    for i,(m,p) in enumerate([(None,None)]+[(m,p) for p in PHASE for m in d["models"]]):
        q,saved = run(freq,r,m,p,reference)
        if i==0:
            reference = saved
        if not np.isfinite(q).all() or q.shape!=(10,20):
            raise ValueError("Invalid measurement")
        file = path/f"{i}.npy"
        np.save(file,q)
        parts[file.name] = f.sha(file)
        print(r,i,flush=True)
    f.write(path/"run.json",dict(parts=parts,library=stamp["library"],worker=f.sha(__file__),plan=PIN))


if __name__=="__main__":
    collect(Path(sys.argv[1]),int(sys.argv[2]))
