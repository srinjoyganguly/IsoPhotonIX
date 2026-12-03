"""Independent vector mode comparisons for the registered etched cross sections, with no remote solver."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time
import numpy as np

BASE=Path(__file__).resolve().parents[1]
PROTOCOL=BASE/'docs/verification/etched-profile-protocol.json'
DIGEST='a1aa8dab56fd53707c7d35046953289ba0f1c0247d833fcf24c731e312b9ca17'


def mpb_mode(scene,r,nclad,ap,wave):
    import meep as mp
    from meep import mpb
    mp.verbosity(0);core=[];cross=[]
    for item in scene['objects']:
        center=mp.Vector3(item['position']['x'],item['position']['y'],0.)
        medium=mp.Medium(index=item['refractive_index'])
        if item['kind']=='box':
            core.append(mp.Block(center=center,size=mp.Vector3(item['size']['x'],item['size']['y'],mp.inf),material=medium))
        elif item['kind']=='polygon':
            # Meep Prism's centre defaults to the vertex centroid. Supply absolute vertices at z=0.
            vertices=[mp.Vector3(center.x+v['x'],center.y+v['y'],0.) for v in item['vertices']]
            core.append(mp.Prism(vertices=vertices,height=mp.inf,axis=mp.Vector3(z=1),material=medium))
        else:raise ValueError('Unexpected compiled cross section.')
    solver=mpb.ModeSolver(geometry_lattice=mp.Lattice(size=mp.Vector3(ap,ap,0)),default_material=mp.Medium(index=nclad),
        geometry=core,num_bands=1,resolution=r,mesh_size=5,tolerance=1e-9,deterministic=True)
    def record(ms,band):
        E=np.asarray(ms.get_efield(band,bloch_phase=False))
        en=np.sum(abs(E)**2,axis=tuple(range(E.ndim-1)))
        cross.append(float(en[0]/(en[0]+en[1])))
    f=1/wave
    k=solver.find_k(mp.NO_PARITY,f,1,1,mp.Vector3(z=1),1e-8,2.85*f,nclad*f*1.0001,3.48*f,record)[0]
    return {'n_eff':float(k/f),'lateral_ex_fraction':cross[-1],'backend_version':mp.__version__,'modes_considered':1}


def tidy_mode(recipe,r,ap,wave):
    import tidy3d as td
    from tidy3d.plugins.mode import ModeSolver
    td.config.simulation.use_local_subpixel=False
    medium=td.Medium(permittivity=recipe['material']['n']**2);h,d=recipe['film_height_um'],recipe['etch_depth_um'];top=h/2
    geo=[td.Structure(geometry=td.Box(center=(0.,-d/2,0.),size=(recipe['wafer_width_um'],h-d,td.inf)),medium=medium)]
    for rail in recipe['rails']:
        c=rail['center_um'];half=(rail['mask_width_um']+2*recipe['side_bias_um'])/2
        # Native top-reference Tidy3D geometry in (x,z), independently tilted along +y.
        prism=td.PolySlab(vertices=[(c-half,-2),(c+half,-2),(c+half,2),(c-half,2)],axis=1,slab_bounds=(top-d,top),
                          reference_plane='top',sidewall_angle=np.deg2rad(recipe['sidewall_angle_deg']))
        geo.append(td.Structure(geometry=prism,medium=medium))
    sim=td.Simulation(size=(ap,ap,.2),structures=geo,medium=td.Medium(permittivity=recipe['cladding_index']**2),
        run_time=1e-12,boundary_spec=td.BoundarySpec.all_sides(boundary=td.Periodic()),grid_spec=td.GridSpec.uniform(dl=1/r))
    data=ModeSolver(simulation=sim,plane=td.Box(size=(ap,ap,0)),freqs=[td.C_0/wave],
                    mode_spec=td.ModeSpec(num_modes=3,target_neff=3.47,precision='double')).solve()
    en=np.array([np.sum(abs(getattr(data,c).isel(f=0).values)**2,axis=(0,1,2)) for c in ('Ex','Ey','Ez')])
    frac=en[0]/(en[0]+en[1]);eff=np.array(data.n_eff.isel(f=0))
    selected=int(np.argmax(eff))
    return {'n_eff':float(eff[selected]),'lateral_ex_fraction':float(frac[selected]),'all_effective_indices':eff.tolist(),
            'all_lateral_ex_fractions':frac.tolist(),'backend_version':td.__version__,'modes_considered':3,
            'local_subpixel':False,'frequency_hz':td.C_0/wave}


def solve(engine,state,output):
    if hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()!=DIGEST:raise ValueError('Optical controls changed.')
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    protocol=json.loads(PROTOCOL.read_bytes());ap=protocol['modes']['cross_section_window_um'];wave=protocol['fixed']['wavelength_um']
    seed=json.loads((state/'a15-r24.json').read_bytes())['recipe']
    records=[]
    for angle in protocol['fixed']['sidewall_angles_deg']:
        recipe={**seed,'sidewall_angle_deg':angle}
        for r in protocol['modes']['meshes_per_um']:
            marker=state/f'mode-{engine}-a{angle}-r{r}.json'
            if not marker.exists():
                tick=time.perf_counter()
                if engine=='mpb':
                    scene=json.loads((state/f'geometry-a{angle}.json').read_bytes())
                    data=mpb_mode(scene,r,recipe['cladding_index'],ap,wave)
                else:data=tidy_mode(recipe,r,ap,wave)
                data.update(engine=engine,angle_deg=angle,resolution_per_um=r,cross_section_window_um=ap,
                            native_wall_seconds=time.perf_counter()-tick,local_cpu_threads=1)
                with marker.open('x') as f:json.dump(data,f,indent=2,allow_nan=False);f.write('\n')
            records.append(json.loads(marker.read_bytes()))
            print(engine,angle,r,records[-1]['n_eff'],records[-1]['lateral_ex_fraction'],flush=True)
    with output.open('x') as f:json.dump(records,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--engine',choices=['mpb','tidy3d'],required=True)
    ap.add_argument('--state',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();solve(a.engine,a.state,a.output)
