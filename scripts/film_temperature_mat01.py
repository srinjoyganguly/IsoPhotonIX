"""Run the registered broadband 1D dispersive film tests with PyMeep."""
from pathlib import Path
import sys

import numpy as np

from scripts import flux_si30 as f, temperature_mat01 as t


def run(freq, r, material=None, reference=None):
    import meep as mp
    v = mp.Vector3
    geometry = []
    if material is not None:
        poles = [mp.LorentzianSusceptibility(frequency=p["resonance_per_um"],
                 gamma=p["gamma_per_um"],sigma=p["delta_epsilon"]) for p in material["poles"]]
        m = mp.Medium(epsilon=material["epsilon_inf"],E_susceptibilities=poles)
        h = t.THICKNESS
        geometry = [mp.Block(center=v(z=h/2),size=v(mp.inf,mp.inf,h),material=m),
                    mp.Block(center=v(z=(h+3)/2),size=v(mp.inf,mp.inf,3-h),material=mp.Medium(index=t.NS))]
    src = mp.Source(mp.GaussianSource(1.27,fwidth=.25,cutoff=6),mp.Ex,center=v(z=-1.5))
    sim = mp.Simulation(cell_size=v(z=6),dimensions=1,boundary_layers=[mp.PML(1)],
                        geometry=geometry,resolution=r,Courant=.5,sources=[src])
    try:
        p = [sim.add_flux(freq,mp.FluxRegion(center=v(z=i),direction=mp.Z),decimation_factor=1)
             for i in (-1,1)]
        e = [sim.add_dft_fields([mp.Ex],freq,center=v(z=i),size=v(),decimation_factor=1) for i in (-1,1)]
        if reference is not None:
            sim.load_minus_flux_data(p[0],reference)
        sim.run(until_after_sources=80)
        np.testing.assert_array_equal(mp.get_flux_freqs(p[0]),freq)
        if sim.fields.dt!=.5/r or sim.fields.last_source_time()!=48:
            raise ValueError("Source clock")
        return (np.array([mp.get_fluxes(m) for m in p]),
                np.array([[np.mean(sim.get_dft_array(m,mp.Ex,i)) for i in range(len(freq))] for m in e]),
                sim.get_flux_data(p[0]) if material is None else None, sim.timestep())
    finally:
        sim.reset_meep()


def collect(file, root, r):
    import meep as mp
    stamp = f.preflight()
    if f.sha(file)!=t.FROZEN or f.sha(t.PLAN)!=t.PIN or r not in (250,500):
        raise ValueError("Changed inputs")
    record = t.json.loads(file.read_bytes())
    freq = 1/np.array(record["wave"])
    mp.verbosity(0)
    folder = root/f"film{r}"
    folder.mkdir()
    parts = {}
    ref = None
    for i,m in enumerate([None]+record["models"]):
        flux,field,saved,steps = run(freq,r,m,ref)
        if not i:
            ref = saved
        piece = folder/f"{i}.npz"
        if not np.isfinite([flux,field]).all():
            raise ValueError("Non-finite fields")
        with piece.open("xb") as out:
            np.savez(out,flux=flux,field=field,steps=steps)
        parts[piece.name] = f.sha(piece)
        print(r,i,steps,flush=True)
    f.write(folder/"run.json",dict(plan=t.PIN,forecast=t.FROZEN,library=stamp["library"],
                                   worker=f.sha(__file__),r=r,parts=parts))


if __name__=="__main__":
    collect(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
