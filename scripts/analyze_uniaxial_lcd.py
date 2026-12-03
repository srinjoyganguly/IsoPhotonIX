"""Compare native transmitted polarization at every stored Lumerical liquid-crystal thickness."""
import argparse
import json
from pathlib import Path
import numpy as np
from reference_uniaxial_lcd import PROTOCOL,PROTOCOL_SHA,digest,native_reference


def ellipse(vector):
    v=np.asarray(vector)
    singular=np.linalg.svd(np.column_stack([v.real,-v.imag]),compute_uv=False)
    return float(singular[1]/singular[0])


def continuum(thickness,wavelength,n0,ne):
    def channel(n):
        rho=(n0-n)/(n0+n)
        u=np.exp(2j*np.pi*n*thickness/wavelength)
        return (1-rho*rho)*u/(1-rho*rho*u*u)
    return ellipse([channel(ne),channel(n0)])


def analyze(state,project):
    cfg=json.loads(PROTOCOL.read_bytes())
    if digest(PROTOCOL)!=PROTOCOL_SHA:raise ValueError('Unexpected Lumerical benchmark protocol.')
    reference=native_reference(project);mesh_reports={}
    for r in cfg['mesh_cells_per_um']:
        folder=state/'lcd'/f'r{r}'
        with np.load(folder/'empty.npz',allow_pickle=False) as ref:
            empty=ref['electric'];ref_drift=float(np.max(abs(empty-ref['early_electric']))/np.max(abs(empty)))
            duration=float(ref['wall_seconds']);native=ref['meep_version'].item()
        p=abs(empty)**2/np.max(abs(empty)**2)
        rows=[]
        for i,(thickness,ratio) in enumerate(zip(reference['thickness_um'],reference['major_minor'],strict=True)):
            with np.load(folder/f'd{i:02d}.npz',allow_pickle=False) as device:
                vec=device['electric'];drift=float(np.max(abs(vec-device['early_electric']))/np.max(abs(empty)))
                actual=ellipse(vec);prior=1/ratio
                theory=continuum(thickness,reference['wavelength_um'],reference['cladding_index'],reference['local_material_index_xyz'][2])
                # Any 400-point temporal scan can miss a continuous principal axis by at most this conservative angle.
                missed=np.sin(np.pi/399)**2
                ceiling=float(np.sqrt((actual**2+(1-actual**2)*missed)/(1-(1-actual**2)*missed)))
                rows.append({'thickness_um':thickness,'lumerical_major_minor':ratio,'meep_major_minor':1/actual,'lumerical_minor_major':prior,
                    'meep_minor_major':actual,'independent_transfer_minor_major':theory,'meep_minus_lumerical':actual-prior,
                    'meep_minus_transfer':actual-theory,'meep_400_sample_minor_major_range':[actual,ceiling],
                    'transmitted_Ex_Ey_real':vec.real.tolist(),'transmitted_Ex_Ey_imag':vec.imag.tolist(),'relative_dft_drift':drift,
                    'steps':int(device['steps']),'time_fs':float(device['actual_elapsed_fs']),'wall_seconds':float(device['wall_seconds']),
                    'sha256':digest(folder/f'd{i:02d}.npz')})
        delta=np.array([v['meep_minus_lumerical'] for v in rows])
        highest=int(np.argmin([v['meep_minor_major'] for v in rows]))
        ref_highest=int(np.argmin(reference['minor_major']))
        worst=float(abs(delta).max());rms=float(np.sqrt(np.mean(delta**2)))
        native_analytic=float(np.max(np.abs([v['meep_minus_transfer'] for v in rows])))
        drift=max(ref_drift,*[v['relative_dft_drift'] for v in rows])
        gates={'all_20_bins_qualified':len(rows)==20 and np.isfinite(delta).all().item() and p.min()>=.01 and drift<=1e-5,
               'stable_minor_major_max':worst<=.025,'stable_minor_major_rms':rms<=.012,
               'peak_thickness':abs(highest-ref_highest)<=1,'independent_transfer':native_analytic<=.025}
        mesh_reports[str(r)]={'native_versions':{'meep':native},'gates':{k:bool(v) for k,v in gates.items()},'passed':all(gates.values()),
            'all_samples':rows,'native_seconds':duration+sum(v['wall_seconds'] for v in rows),'matched_reference_sha256':digest(folder/'empty.npz'),
            'minimum_relative_reference_polarization_power':float(min(p)),'maximum_relative_dft_drift':drift,
            'maximum_abs_minor_major_difference':worst,'rms_minor_major_difference':rms,'maximum_abs_independent_transfer_difference':native_analytic,
            'maximum_abs_major_minor_difference':max(abs(v['lumerical_major_minor']-v['meep_major_minor']) for v in rows),
            'best_meep_index':highest,'best_lumerical_index':ref_highest,'best_meep_thickness_um':rows[highest]['thickness_um'],
            'best_lumerical_thickness_um':rows[ref_highest]['thickness_um']}
    return {'schema':'isophotonix-uniaxial-lumerical-lcd-result','schema_version':1,'registered_protocol_sha256':PROTOCOL_SHA,
        'vendor':reference,'meshes':mesh_reports,'primary_finest_mesh_pass':mesh_reports[str(max(cfg['mesh_cells_per_um']))]['passed'],
        'scope':'Independent local full-wave native run at 20 vendor thicknesses; observable is transmitted polarization ellipticity in the zeroth order. No fitted phase, no interpolation and no vendor software execution.'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state',type=Path,required=True)
    p.add_argument('project',type=Path);p.add_argument('-o','--output',required=True,type=Path);args=p.parse_args()
    data=analyze(args.state,args.project)
    with args.output.open('x') as f:json.dump(data,f,indent=2,allow_nan=False);f.write('\n')
