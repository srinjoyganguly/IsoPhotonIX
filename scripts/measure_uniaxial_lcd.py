"""Run the public liquid-crystal thickness sweep with the native IsoPhotonIX Meep tensor mapping."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import meep as mp
from reference_uniaxial_lcd import PROTOCOL,PROTOCOL_SHA,digest,native_reference


def acquire(state,project):
    if digest(PROTOCOL)!=PROTOCOL_SHA:raise ValueError('Registered comparison changed.')
    cfg=json.loads(PROTOCOL.read_bytes());ref=native_reference(project)
    wave=ref['wavelength_um'];n=ref['cladding_index'];indices=ref['local_material_index_xyz']
    if not (np.isclose(wave,.55) and indices==[1.5,1.5,1.6] and n==1.5 and ref['incident_polarization_deg']==45
            and np.allclose(ref['director_theta_phi_rad'],[np.pi/2,0]) and np.allclose(ref['thickness_um'],np.linspace(2,3,20))):
        raise ValueError('Native vendor physical inputs differ from registered configuration.')
    frozen=state/'runtime-snapshot';sys.path.insert(0,str(frozen))
    from backend.voxel_material import native_medium
    from backend.geometry_draft import uniaxial_tensor
    src=frozen/'scripts/measure_uniaxial_slab.py'
    if digest(src)!=json.loads((state/'inputs.json').read_bytes())['slab_driver_sha256']:raise ValueError('Frozen acquisition dependency changed.')
    spec=importlib.util.spec_from_file_location('frozen_acquire',src);driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)
    root=state/'lcd';root.mkdir(exist_ok=True);mp.verbosity(0)
    material={'model':'uniaxial','n_ordinary':indices[0],'n_extraordinary':indices[2],
              'polar_deg':math.degrees(ref['director_theta_phi_rad'][0]),'azimuth_deg':math.degrees(ref['director_theta_phi_rad'][1])}
    epsilon=uniaxial_tensor(material)
    source_frequency=1/wave
    for resolution in cfg['mesh_cells_per_um']:
        folder=root/f'r{resolution}';folder.mkdir(exist_ok=True)
        for case,thickness in [('empty',0.)]+[(f'd{i:02d}',v) for i,v in enumerate(ref['thickness_um'])]:
            target=folder/(case+'.npz')
            signature=hashlib.sha256(json.dumps([PROTOCOL_SHA,digest(Path(__file__)),digest(src),digest(frozen/'backend/geometry_draft.py'),
                digest(frozen/'backend/voxel_material.py'),mp.__version__,np.__version__,resolution,thickness],sort_keys=True).encode()).hexdigest()
            if target.exists():
                with np.load(target,allow_pickle=False) as d:
                    if (d['signature'].item()!=signature or d['electric'].shape!=(2,) or not np.isfinite(d['electric']).all()):
                        raise ValueError('Unusable or changed numerical checkpoint '+str(target))
                continue
            started=time.perf_counter();period=2/resolution
            sim=mp.Simulation(cell_size=mp.Vector3(period,period,7.),dimensions=3,resolution=resolution,Courant=.5,
                k_point=mp.Vector3(),eps_averaging=False,boundary_layers=[mp.PML(.7,direction=mp.Z)],
                default_material=mp.Medium(index=n),geometry=[mp.Block(size=mp.Vector3(mp.inf,mp.inf,thickness),material=native_medium(mp,material))] if thickness else [],
                sources=[mp.Source(mp.GaussianSource(frequency=source_frequency,fwidth=source_frequency/8.,cutoff=6),amplitude=2**-.5,
                    component=c,center=mp.Vector3(z=-2.25),size=mp.Vector3(period,period)) for c in (mp.Ex,mp.Ey)])
            try:
                monitor=sim.add_dft_fields([mp.Ex,mp.Ey],source_frequency,0,1,center=mp.Vector3(z=2.25),size=mp.Vector3(period,period),decimation_factor=1)
                def electric():
                    return np.array([np.mean(sim.get_dft_array(monitor,c,0)) for c in (mp.Ex,mp.Ey)])
                sim.run(until_after_sources=12.);first=electric()
                sim.run(until=12.);last=electric()
                driver.write_checkpoint(target,dict(signature=signature,electric=last,early_electric=first,epsilon_relative_xyz=epsilon,
                     resolution=resolution,thickness_um=thickness,wavelength_um=wave,steps=int(sim.timestep()),actual_elapsed_fs=sim.meep_time()/.299792458,
                     wall_seconds=time.perf_counter()-started,meep_version=mp.__version__,numpy_version=np.__version__))
                print(resolution,case,round(time.perf_counter()-started,2),flush=True)
            finally:sim.reset_meep()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state',required=True,type=Path);p.add_argument('vendor_project',type=Path)
    args=p.parse_args();acquire(args.state.resolve(),args.vendor_project.resolve())
