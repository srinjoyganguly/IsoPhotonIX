"""Transverse-periodic 3D Maxwell control with the same native voxel material builder as finite layouts."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import meep as mp
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.voxel_material import cuboid_ranges,native_cuboids,native_medium

C=.299792458
PROTOCOL=ROOT/'docs/verification/causal-layout-protocol.json'


def acquire(res,state,dimensions=3):
    source_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    builder_hash=hashlib.sha256((ROOT/'backend/voxel_material.py').read_bytes()).hexdigest()
    config=dict(epsilon_inf=2.25,poles=[dict(delta_epsilon=.8,resonance_per_um=.81,gamma_per_um=.06)])
    nx=4;d=nx/res
    shade=np.zeros((nx,nx,8*res),np.uint8);z=(np.arange(8*res)+.5-4*res)/res
    shade[:,:,abs(z)<.25]=1
    geometry=native_cuboids(mp,cuboid_ranges(shade),shade.shape,res,{1:native_medium(mp,config)})
    lo,hi=1/1.68,1/1.42;f0=(hi+lo)/2;span=hi-lo
    if dimensions==1:
        geometry=[mp.Block(center=mp.Vector3(),size=mp.Vector3(mp.inf,mp.inf,.5),material=native_medium(mp,config))]
    transverse=d if dimensions==3 else 0.
    volume=mp.Vector3(transverse,transverse,0);n=9
    def run(device,negative=None):
        started=time.perf_counter()
        sim=mp.Simulation(dimensions=dimensions,k_point=mp.Vector3() if dimensions==3 else None,cell_size=mp.Vector3(transverse,transverse,8),
          resolution=res,eps_averaging=False,boundary_layers=[mp.PML(1,direction=mp.Z)],geometry=geometry if device else [],
          sources=[mp.Source(mp.GaussianSource(f0,fwidth=2*span,cutoff=6),component=mp.Ex,center=mp.Vector3(z=-2.25),size=volume)])
        try:
            monitors=[sim.add_dft_fields([mp.Ex],f0,span,n,center=mp.Vector3(z=p),size=mp.Vector3(),decimation_factor=1)
                for p in (-1.5,1.5)]
            flux=[sim.add_flux(f0,span,n,mp.FluxRegion(center=mp.Vector3(z=p),size=volume,direction=mp.Z),
                               decimation_factor=1) for p in (-1.5,1.5)]
            if negative is not None:sim.load_minus_flux_data(flux[0],negative)
            def sample():
                return np.asarray([[complex(np.asarray(sim.get_dft_array(m,mp.Ex,i)).item()) for i in range(n)]
                    for m in monitors])[:,::-1]
            sim.run(until_after_sources=240*C);early=sample();sim.run(until=240*C);late=sample()
            return dict(early=early,late=late,flux=np.asarray([mp.get_fluxes(m) for m in flux])[:,::-1],
                neg=None if device else sim.get_flux_data(flux[0]),steps=int(sim.timestep()),wall_seconds=time.perf_counter()-started)
        finally:sim.reset_meep()
    mp.verbosity(0)
    ref=run(False);film=run(True,ref.pop('neg'));film.pop('neg')
    f=np.linspace(lo,hi,n)[::-1];k=2*np.pi*f
    r=(film['late'][0]-ref['late'][0])/ref['late'][0]*np.exp(-2j*k*1.25)
    t=film['late'][1]/ref['late'][1]*np.exp(1j*k*.5)
    drift=np.max(np.maximum(abs(ref['late']-ref['early']),abs(film['late']-film['early']))/abs(ref['late']),axis=0)
    valid=(np.all(abs(ref['late'])**2>np.max(abs(ref['late'])**2,axis=1)[:,None]*1e-6,axis=0)&
           (drift<=1e-5)&(ref['flux']>0).all(axis=0))
    stage={key:{k:val.pop(k) for k in ('steps','wall_seconds')} for key,val in [('reference',ref),('film',film)]}
    arrays={prefix+'_'+key:a for prefix,record in [('ref',ref),('film',film)] for key,a in record.items()}
    state.mkdir(parents=True,exist_ok=True)
    basename=state/(f'periodic-r{res}' if dimensions==3 else f'unsmoothed-1d-r{res}')
    with basename.with_suffix('.npz').open('xb') as file:
        np.savez_compressed(file,r=r,t=t,wavelength_um=1/f,drift=drift,valid=valid,**arrays)
    meta=dict(schema='isophotonix-3d-periodic-material-control-v1',resolution=res,
        dimensions=dimensions,grid=list(shade.shape) if dimensions==3 else [8*res],cells=shade.size if dimensions==3 else 8*res,
        transverse_period_um=transverse,stage_records=stage,
        source_sha256=source_hash,material_builder_sha256=builder_hash,
        protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        numerical_sha256=hashlib.sha256(basename.with_suffix('.npz').read_bytes()).hexdigest(),
        meep_version=mp.__version__,valid_bins=int(valid.sum()))
    with basename.with_suffix('.json').open('x') as file:json.dump(meta,file,indent=2)
    return meta


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state',required=True,type=Path)
    p.add_argument('--refinement',action='store_true');args=p.parse_args()
    refinement=ROOT/'docs/verification/causal-layout-refinement-protocol.json'
    registration=json.loads(refinement.read_bytes()) if args.refinement else None
    if registration and not (args.state/'unsmoothed-1d-r128.json').exists():
        print(json.dumps(acquire(128,args.state,dimensions=1)),flush=True)
    meshes=json.loads(PROTOCOL.read_bytes())['control']['resolutions']
    for res in (meshes+[registration['additional_resolution']] if registration else meshes):
        marker=args.state/f'periodic-r{res}.json'
        if marker.exists():
            m=json.loads(marker.read_bytes())
            if hashlib.sha256(marker.with_suffix('.npz').read_bytes()).hexdigest()!=m['numerical_sha256']:
                raise ValueError('Previously acquired control data checksum changed.')
            continue
        print(json.dumps(acquire(res,args.state)),flush=True)
