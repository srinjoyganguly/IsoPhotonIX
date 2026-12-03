"""Separate known longitudinal Yee dispersion from transverse-guide material sampling."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scripts.check_hierarchy_port_dispersion import WAVELENGTHS

ROOT=Path(__file__).resolve().parents[1]
PROOF=ROOT/'docs/verification'
MESHES=(16,20,28)
COURANT=.5


def effective_frequency(f,dx):
    dt=COURANT*dx
    return math.sin(math.pi*f*dt)/(math.pi*dt)


def predicted_index(f,dx,n_at_effective_frequency):
    beta=2*math.pi*effective_frequency(f,dx)*n_at_effective_frequency
    return 2*math.asin(dx*beta/2)/(dx*2*math.pi*f)


def homogeneous():
    import meep as mp
    mp.verbosity(0)
    rows=[]
    for mesh in MESHES:
        for n in (2.,3.48):
            sim=mp.Simulation(dimensions=1,cell_size=mp.Vector3(z=22),resolution=mesh,Courant=COURANT,
                default_material=mp.Medium(index=n),boundary_layers=[mp.PML(3)],
                sources=[mp.Source(mp.GaussianSource(1/1.55,fwidth=.12,cutoff=7),component=mp.Ex,center=mp.Vector3(z=-6))])
            dft=sim.add_dft_fields([mp.Ex],1/1.55,.04,3,center=mp.Vector3(z=2),size=mp.Vector3(z=3),decimation_factor=1)
            try:
                sim.run(until_after_sources=200)
                z=np.asarray(sim.get_array_metadata(dft_cell=dft)[2])
                for j,w in enumerate(WAVELENGTHS):
                    e=np.asarray(sim.get_dft_array(dft,mp.Ex,j)).reshape(-1)
                    # The two half-weight DFT endpoints are omitted from the spatial fit.
                    phase=np.unwrap(np.angle(e[1:-1]))
                    slope,offset=np.polyfit(z[1:-1],phase,1)
                    observation=slope*w/(2*np.pi)
                    prediction=predicted_index(1/w,1/mesh,n)
                    rows.append(dict(mesh=mesh,n=n,wavelength_um=w,observed=float(observation),predicted=prediction,
                        error=float(abs(observation-prediction)),rms_rad=float(np.sqrt(np.mean((phase-(slope*z[1:-1]+offset))**2))),
                        steps=int(sim.timestep()),within_gate=bool(abs(observation-prediction)<=1e-4 and abs(observation-prediction)<abs(observation-n))))
            finally:sim.reset_meep()
    return rows


def fem():
    from scripts.check_measured_corners_fem import solve
    rows=[]
    for count,flip in ((14,False),(18,True)):
        for mesh in MESHES:
            for w in WAVELENGTHS:
                if count==18 and abs(w-1.55)>1e-9:continue
                f=1/w;eff=effective_frequency(f,1/mesh)
                mode=solve(.5,.25,count,4.,flip,2,top=.5,wavelength=1/eff,core=3.48,cladding=1.45,guess=3.475)
                if mode['quasi_te_fraction']<.8:raise ValueError("The independent physical guide mode changed.")
                rows.append(dict(mesh=mesh,wavelength_um=w,effective_wavelength_um=1/eff,fem_cells=count,
                                 predicted_index=predicted_index(f,1/mesh,mode['neff']),mode=mode))
    return rows


def assess(folder):
    native=json.loads((PROOF/'hierarchy-travelling-phase.json').read_bytes())
    protocol=PROOF/'hierarchy-longitudinal-yee-protocol.json'
    reference=json.loads((folder/'homogeneous.json').read_bytes())
    solutions=json.loads((folder/'fem.json').read_bytes())
    rows=[]
    for f in solutions:
        mesh,w=f['mesh'],f['wavelength_um']
        values=[c for s in native['stages'] if s['mesh']==mesh for c in s['channels'] if abs(c['wavelength_um']-w)<1e-10]
        if len(values)!=2:raise ValueError("Expected both measured directions.")
        measured=float(np.mean([v['late_Ey_index'] for v in values]))
        physical=values[0]['independent_FEM_index'];prediction=f['predicted_index']
        residual=2*np.pi*19*(measured-prediction)/w
        rows.append(dict(**f,measured_index=measured,physical_index=physical,
                         raw_19um_phase_difference_rad=float(2*np.pi*19*(measured-physical)/w),
                         residual_19um_phase_rad=float(residual),within_012_rad=bool(abs(residual)<=.12)))
    return dict(protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),homogeneous=reference,
                homogeneous_passes=sum(r['within_gate'] for r in reference),guide=rows,
                model='Longitudinal finite differences applied to the independent continuum transverse guide.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('homogeneous','fem','assess'));p.add_argument('folder',type=Path)
    a=p.parse_args();a.folder.mkdir(parents=True,exist_ok=True)
    result=homogeneous() if a.mode=='homogeneous' else fem() if a.mode=='fem' else assess(a.folder)
    with (a.folder/(a.mode+'.json')).open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
