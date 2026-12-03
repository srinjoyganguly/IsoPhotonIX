"""Acquire native vector DFT fields and flux for the registered reciprocal uniaxial slab."""
import argparse
import json
from pathlib import Path
import hashlib
import os
import tempfile
import platform
import sys
import time
import numpy as np
import meep as mp

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.voxel_material import native_medium

C=.299792458
SOURCE=-1.75
LEFT=-1.0
RIGHT=1.0
LENGTH=6.
PML=.75
POST_SOURCE_UM=36.
EXPECTED_PROTOCOL='d70b80fe0e64ee04a085793f7ed0291fcfbede9ce6049eb75158684a91bc3e22'


def measure(config,material,resolution,polarization,incident=None):
    started=time.perf_counter()
    thickness=config['slab']['thickness_um'] if 'thickness_um' in config['slab'] else 1.
    frequency_min,frequency_max=1/1.65,1/1.45
    center=(frequency_min+frequency_max)/2;band=frequency_max-frequency_min;count=5
    period=2/resolution
    sim=mp.Simulation(cell_size=mp.Vector3(period,period,LENGTH),dimensions=3,resolution=resolution,Courant=.5,
        k_point=mp.Vector3(),eps_averaging=False,
        geometry=[mp.Block(size=mp.Vector3(mp.inf,mp.inf,thickness),material=native_medium(mp,material))] if material else [],
        boundary_layers=[mp.PML(PML,direction=mp.Z)],
        sources=[mp.Source(mp.GaussianSource(frequency=center,fwidth=2*band,cutoff=6),
            center=mp.Vector3(z=SOURCE),size=mp.Vector3(period,period),component=(mp.Ex,mp.Ey)[polarization])])
    try:
        positions=(LEFT,RIGHT);plane=mp.Vector3(period,period)
        monitors=[sim.add_dft_fields([mp.Ex,mp.Ey],center,band,count,center=mp.Vector3(z=z),size=plane,decimation_factor=1) for z in positions]
        flux=[sim.add_flux(center,band,count,mp.FluxRegion(center=mp.Vector3(z=z),size=plane,direction=mp.Z),decimation_factor=1) for z in positions]
        if incident is not None:sim.load_minus_flux_data(flux[0],incident)
        def sample():
            fields=np.empty((2,count,2),complex)
            nonuniform=0.
            for j,monitor in enumerate(monitors):
                for i in range(count):
                    for k,component in enumerate((mp.Ex,mp.Ey)):
                        values=np.asarray(sim.get_dft_array(monitor,component,i))
                        fields[j,i,k]=values.mean()
                        nonuniform=max(nonuniform,float(np.abs(values-values.mean()).max()))
            return fields[:,::-1,:],nonuniform
        sim.run(until_after_sources=POST_SOURCE_UM/2);early,_=sample()
        sim.run(until=POST_SOURCE_UM/2);final,nonuniform=sample()
        freq=np.array(mp.get_flux_freqs(flux[0]))[::-1]
        native_flux=sim.get_flux_data(flux[0]) if incident is None else None
        return (dict(frequency_per_um=freq,wavelength_um=1/freq,early_dft=early,final_dft=final,
                     flux=np.array([mp.get_fluxes(m) for m in flux])[:,::-1],
                     transverse_dft_max_abs_deviation=nonuniform,steps=int(sim.timestep()),
                     elapsed_fs=sim.meep_time()/C,wall_seconds=time.perf_counter()-started),native_flux)
    finally:sim.reset_meep()


def frozen_material(case):
    return {'id':'crystal','name':'Benchmark uniaxial dielectric','model':'uniaxial','n_ordinary':case['ordinary'],
            'n_extraordinary':case['extraordinary'],'polar_deg':case['polar'],'azimuth_deg':case['azimuth'],
            'reference_wavelength_um':1.55,'source':'Declared analytical Jones benchmark','notes':'Lossless fixed principal indices.'}


def write_checkpoint(path,data):
    """Publish a complete local checkpoint once, including interruption recovery."""
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.npz',delete=False) as tmp:
        temporary=Path(tmp.name)
        try:
            np.savez_compressed(tmp,**data)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.link(temporary,path)
        finally:
            temporary.unlink(missing_ok=True)


def validate_checkpoint(path,signature,vacuum):
    with np.load(path,allow_pickle=False) as data:
        if data['run_signature'].item()!=signature:
            raise ValueError(f'Existing source, geometry or environment differs for {path}.')
        for key,shape in [('early_dft',(2,5,2)),('final_dft',(2,5,2)),('flux',(2,5)),('wavelength_um',(5,))]:
            if data[key].shape!=shape or not np.isfinite(data[key]).all():
                raise ValueError(f'Incomplete or nonfinite {key} in {path}.')
        if vacuum:
            if not data['flux_e'].size or not data['flux_h'].size:
                raise ValueError(f'Empty vacuum flux checkpoint in {path}.')
            return mp.FluxData(E=data['flux_e'].copy(),H=data['flux_h'].copy())
    return None


def execute(state,protocol):
    raw=protocol.read_bytes();digest=hashlib.sha256(raw).hexdigest()
    if digest!=EXPECTED_PROTOCOL:raise ValueError('Registered slab protocol differs.')
    cfg=json.loads(raw);mp.verbosity(0)
    sources=[Path(__file__),ROOT/'backend/voxel_material.py',ROOT/'backend/geometry_draft.py']
    physics_hash=hashlib.sha256(b''.join(p.read_bytes() for p in sources)).hexdigest()
    def signature(resolution,polarization,case):
        inputs=[digest,physics_hash,mp.__version__,np.__version__,resolution,polarization,case]
        return hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()
    for resolution in cfg['slab']['meshes_cells_per_um']:
        for polarization in (0,1):
            group=state/f'r{resolution}'/('Ex','Ey')[polarization]; group.mkdir(parents=True,exist_ok=True)
            ref_file=group/'vacuum.npz'
            ref_signature=signature(resolution,polarization,'vacuum')
            if ref_file.exists():
                incident=validate_checkpoint(ref_file,ref_signature,True)
            else:
                data,incident=measure(cfg,None,resolution,polarization)
                write_checkpoint(ref_file,dict(**data,flux_e=incident.E,flux_h=incident.H,run_signature=ref_signature))
            for case in cfg['slab']['cases']:
                target=group/(case['name']+'.npz')
                case_signature=signature(resolution,polarization,case)
                if target.exists():
                    validate_checkpoint(target,case_signature,False)
                    continue
                data,_=measure(cfg,frozen_material(case),resolution,polarization,incident)
                write_checkpoint(target,dict(**data,run_signature=case_signature))
                print(resolution,('Ex','Ey')[polarization],case['name'],round(data['wall_seconds'],3),flush=True)
    versions={'meep':mp.__version__,'python':platform.python_version(),'numpy':np.__version__,'actual_target':'CPU',
        'coefficient_and_driver_sha256':physics_hash,'protocol_sha256':digest,'z_length_um':LENGTH,'transverse_cells':[2,2],'periodic_transverse_k':[0,0],
        'source_z_um':SOURCE,'reference_planes_z_um':[LEFT,RIGHT],'pml_um':PML,'source_off_run_time_um':POST_SOURCE_UM,
        'pulse':'Gaussian; fwidth=2*frequency_span; cutoff=6','array_order':'monitor(z), increasing wavelength, E component (x,y)'}
    (state/'settings.json').write_text(json.dumps(versions,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--state',required=True,type=Path)
    parser.add_argument('--protocol',default=ROOT/'docs/verification/uniaxial-material-protocol.json',type=Path)
    args=parser.parse_args();execute(args.state.resolve(),args.protocol)
