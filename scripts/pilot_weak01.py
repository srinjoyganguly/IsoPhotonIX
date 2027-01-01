"""Replay pilot controls, including the rejected magnetic sampling order."""
from unittest.mock import patch
import numpy as np
from scripts import flux_weak01 as f
from scripts.flux_weak01 import model,phase


def axes(s):
    def misplaced(sample,ey,ez,hz,mhy):
        return np.array([sample(ey,0),sample(ez,1),-sample(mhy,0),sample(hz,1)])
    with patch.object(s,"ROOT",model.ROOT.parent/"phase-check"):
        s.stage(16).mkdir(exist_ok=True,parents=True)
        corrected = phase.predict(s,16,500,6,new=True)
        with patch.object(phase,"tangential",misplaced):
            old = phase.predict(s,16,500,6)
    if old["id"]!=corrected["id"] or old["ok"] or not corrected["ok"]:
        raise ValueError("Expected a failed negative control on the same data")
    return dict(corrected=corrected,rejected_overlap=old["match"])


def pulse(mp,s):
    from measure_vector_step_meep import FREQ
    r,v = 8,mp.Vector3
    folder = model.ROOT.parent/"pulse-check"
    folder.mkdir(exist_ok=True)
    sim = mp.Simulation(cell_size=v(6,6,6),resolution=r,k_point=v(),
        symmetries=[mp.Mirror(mp.Y),mp.Mirror(mp.Z)],
        sources=[mp.Source(mp.GaussianSource(FREQ,fwidth=.7,cutoff=3.5),
                          center=v(-1.875,.25,.25),component=mp.Ey)],
        boundary_layers=[mp.PML(.5)])
    try:
        sensors = list(f.monitors(mp,sim))
        cs = [mp.Ey,mp.Ez,mp.Hy,mp.Hz]
        size = v(0,5,5)
        planes = (-1.25,1.25)
        fields = [sim.add_dft_fields(cs,[FREQ],center=v(x),size=size,decimation_factor=1) for x in planes]
        flux = [sim.add_flux(FREQ,0,1,mp.FluxRegion(center=v(x),size=size,direction=mp.X),
                             decimation_factor=1) for x in planes]+list(s.b.faces(sim))
        sim.run(until_after_sources=16)
        f.snapshot(s.m,sim,sensors,folder,dict(pulse=True),0)
        w = sim.get_array_metadata(dft_cell=fields[0])[-1]
        net = np.array([mp.get_fluxes(o)[0] for o in flux])
        pairs = []
        with np.load(folder/"face-0.npz") as raw:
            def get(i,k):
                return [raw[f"{i}-{k}-{j}"] for j in range(4)]
            for i,cell in enumerate(fields):
                centered = np.array([sim.get_dft_array(cell,c,0).squeeze() for c in cs])
                pairs.append(f.paired(np.array([get(i,-1),get(i,1)]),centered,w,net[i])[:2])
            q = np.array([sign*f.staggered(get(i,0),(20,40,40),i//2,r)
                          for i,sign in enumerate(f.SIGNS)])
        net[0] *= -1
        native,yee = [row.sum()/abs(row[0]) for row in (net,q)]
        return dict(id=s.m.sha(folder/"face-0.json"),native=native,yee=yee,pairs=pairs)
    finally:
        sim.reset_meep()


if __name__=="__main__":
    from scripts.review_weaksolid30 import archive
    with model.session() as (mp,s,_,sites):
        ids = list(map(s.m.sha,(__file__,model.__file__,phase.__file__,f.__file__)))
        record = dict(workers=ids,sites=sites,axes=axes(s),pulse=pulse(mp,s))
        archive(record,s.m.DOC/"pilot-weak01.json.gz")
