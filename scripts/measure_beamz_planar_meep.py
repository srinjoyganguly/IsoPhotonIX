"""Independent 2D native Meep control for the registered physical BeamZ planar gap."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import meep as mp
import numpy as np


def stage(mesh, gap, folder, extended=False, *, width=1., fill_index=None):
    waves=np.array([1.5,1.55,1.6]);f=1/waves
    core=mp.Medium(index=2.)
    solids=[mp.Block(center=mp.Vector3(),size=mp.Vector3(mp.inf,width,mp.inf),material=core)]
    if gap:solids=[mp.Block(center=mp.Vector3(s*(2+gap/4),0),size=mp.Vector3(4-gap/2,width,mp.inf),material=core) for s in (-1,1)]
    if gap and fill_index is not None:
        solids.append(mp.Block(center=mp.Vector3(),size=mp.Vector3(gap,width,mp.inf),material=mp.Medium(index=fill_index)))
    positions=(-2.,2.) if extended else (-1.,1.)
    src=mp.EigenModeSource(mp.GaussianSource(frequency=1/1.55,fwidth=.16/1.55,cutoff=4),center=mp.Vector3(-2.75 if extended else -2.5,0),size=mp.Vector3(0,4.5),
                 direction=mp.X,eig_band=1,eig_parity=mp.ODD_Z,eig_match_freq=True,eig_resolution=mesh)
    sim=mp.Simulation(resolution=mesh,cell_size=mp.Vector3(8,6),geometry=solids,sources=[src],boundary_layers=[mp.PML(.75)],default_material=mp.Medium(index=1.44))
    ports=[sim.add_mode_monitor(f,mp.ModeRegion(center=mp.Vector3(x,0),size=mp.Vector3(0,4.5))) for x in positions]
    contours=[sim.add_dft_fields([mp.Ez],f,center=mp.Vector3(x,0),size=mp.Vector3(),yee_grid=False) for x in positions]
    a=[];dft=[];ts=[];t0=time.perf_counter()
    for late in (False,True):
        if late:sim.run(until=30)
        else:sim.run(until_after_sources=60)
        ts.append(sim.meep_time())
        for monitor in ports:
            if not np.allclose(mp.get_flux_freqs(monitor),f,rtol=1e-13,atol=0):raise ValueError('Native monitor frequencies changed.')
        a.append([sim.get_eigenmode_coefficients(p,[1],eig_parity=mp.ODD_Z,direction=mp.X,eig_resolution=mesh,eig_tolerance=1e-11).alpha[0] for p in ports])
        dft.append([[np.asarray(sim.get_dft_array(p,mp.Ez,k)).item() for k in range(len(f))] for p in contours])
    file=folder/('meep-'+('gap' if gap else 'straight')+'-r'+str(mesh)+'.npz')
    np.savez_compressed(file,wavelength_um=waves,plane_x_um=positions,time_um_over_c=ts,coefficients=a,center_ez=dft)
    sim.reset_meep()
    m=dict(mesh=mesh,gap_um=gap,width_um=width,fill_index=fill_index,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),wall_s=time.perf_counter()-t0,meep=mp.__version__,time_um_over_c=ts)
    file.with_suffix('.json').write_text(json.dumps(m,indent=2)+chr(10));print(m,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('--gap',type=float,default=.375);p.add_argument('--extended',action='store_true');p.add_argument('--mesh',type=int,nargs='+',default=[24,48]);a=p.parse_args();a.folder.mkdir(parents=True,exist_ok=True);mp.verbosity(0)
    for res in a.mesh:
        for gap in (0.,a.gap):stage(res,gap,a.folder,a.extended)
