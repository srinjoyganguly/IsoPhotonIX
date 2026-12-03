"""Independently reconstruct finite-film r/t from measured tables and compare to raw Meep acquisitions."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from backend.film_results import validate_arrays
from backend.geometry_draft import evaluate_material
from backend.material_fit import FitRequest, example_table, fit_optical_table

ROOT = Path(__file__).resolve().parents[1]


def slab(wavelength, index, thickness):
    phase = np.exp(2j*np.pi*index*thickness/wavelength)
    interface = (1-index)/(1+index)
    denominator = 1-(interface*phase)**2
    return interface*(1-phase**2)/denominator,(1-interface**2)*phase/denominator


def compare(waves, n, k, native, thick):
    reflected,transmitted=slab(waves,n+1j*k,thick)
    powers=[abs(v)**2 for v in (reflected,transmitted)]
    observed=[native['r'],native['t']]
    phase_error=[]
    for ref,obs in zip((reflected,transmitted),observed,strict=True):
        eligible=(abs(obs)**2>.01)&(abs(ref)**2>.01)
        if eligible.any():
            phase_error.extend(abs(np.angle(obs[eligible]*ref[eligible].conjugate())).tolist())
    errors=dict(max_power=float(max(np.max(abs(abs(obs)**2-p)) for obs,p in zip(observed,powers,strict=True))),
                max_complex=float(max(np.max(abs(obs-ref)) for obs,ref in zip(observed,(reflected,transmitted),strict=True))),
                max_absorption=float(np.max(abs(native['A']-(1-powers[0]-powers[1])))),
                max_eligible_phase_rad=max(phase_error,default=None))
    limits=dict(max_power=.025,max_complex=.04,max_absorption=.012,max_eligible_phase_rad=.06)
    return dict(errors=errors,limits=limits,checks={key:val<=limits[key] if val is not None else None for key,val in errors.items()},
                eligible_phase_channels=len(phase_error),sample_count=len(waves),
                source_prediction=dict(r_real=reflected.real.tolist(),r_imag=reflected.imag.tolist(),
                                       t_real=transmitted.real.tolist(),t_imag=transmitted.imag.tolist()))


def check(state,tickets,stem='film',method='fixed-dictionary',weighting='absolute'):
    table=example_table()
    spec=FitRequest(table=table,method=method,weighting=weighting)
    active=fit_optical_table(spec)
    proto=ROOT/'docs/verification/material-fit-protocol.json'
    report={'schema':'isophotonix-optical-fit-film-qualification-v1','protocol_sha256':hashlib.sha256(proto.read_bytes()).hexdigest(),
            'table_sha256':active['table_sha256'],'publication':table['source'],'temperature_K':table['temperature_K'],
            'material_model':method,'weighting':weighting,'fit_checks':active['checks'],'held_out_errors':active['held_out_errors'],
            'scope':'Simulated normal-incidence scattering compared with a slab model using interpolated measured optical constants. No film experiment was performed.',
            'meshes':[]}
    for level in (128,256):
        ticket=json.loads((tickets/f'{stem}-r{level}.json').read_bytes())
        folder=state/'runs'/ticket['job']
        m=json.loads((folder/'metadata.json').read_bytes()); cfg=m['config']
        assert cfg['resolution']==level and m['actual_device'].lower()=='cpu' and m['solver'].lower()=='meep'
        a=validate_arrays(folder,cfg);waves=a['wavelength_um']
        assert len(waves)==9 and a['valid_bin'].all()
        film=cfg['geometry']['objects'][0]; mat=cfg['geometry']['materials'][0]; thickness=film['size']['z']
        assert thickness==.35 and np.allclose(waves[[0,-1]],[.81,.95])
        assert mat['poles']==active['material']['poles'] and mat['epsilon_inf']==active['material']['epsilon_inf']
        n,k=(np.interp(waves,table['wavelength_um'],table[key]) for key in ('n','k'))
        sampled=[evaluate_material(mat,float(x)) for x in waves]
        item={'cells_per_um':level,'job':ticket['job'],'array_sha256':hashlib.sha256((folder/'arrays.npz').read_bytes()).hexdigest(),
              'wavelength_um':waves.tolist(),'face_z_um':m['face_z_um'],'time_steps':m['time_steps'],'grid_cells':m['grid_cells'],
              'worker_seconds':m['total_seconds'],'native_versions':m['versions'],'max_dft_drift':float(a['drift'].max()),
              'native_R':a['R'].tolist(),'native_T':a['T'].tolist(),'native_A':a['A'].tolist(),
              'source_table_transfer':compare(waves,n,k,a,thickness),
              'fitted_model_transfer':compare(waves,np.array([v['n'] for v in sampled]),np.array([v['k'] for v in sampled]),a,thickness)}
        report['meshes'].append(item)
    report['finest_source_table_transfer_passed']=all(report['meshes'][-1]['source_table_transfer']['checks'].values())
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state',type=Path,required=True);parser.add_argument('--tickets',type=Path,required=True)
    parser.add_argument('--stem',default='film');parser.add_argument('--method',default='fixed-dictionary')
    parser.add_argument('--weighting',default='absolute');parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    outcome=check(args.state,args.tickets,args.stem,args.method,args.weighting)
    args.output.write_text(json.dumps(outcome,indent=2,allow_nan=False)+'\n')
    print([(m['cells_per_um'],m['source_table_transfer']['errors']) for m in outcome['meshes']])
