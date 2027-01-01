"""Acquire one fixed-port loaded ring or its matched upper/lower TE reference."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

import numpy as np

PROTOCOL=Path('docs/verification/loaded-ring-x-registration-protocol.json')
ROLES=('bottom-reference','top-reference','zero','plus-half','minus-half')
SHIFTS={'bottom-reference':0.,'top-reference':0.,'zero':0.,'plus-half':.5,'minus-half':-.5}
SOURCE_KEYS=('source_E','source_H','source_offset_E','source_offset_H')
ROOT=Path(__file__).resolve().parents[1]


def registered_input(path):
    # Frozen workers carry the original files without the checkout catalogue.
    path=Path(path)
    if path.name.endswith('-t3200-reciprocal-wall.json') and (ROOT/'docs/datasets/manifest.json').is_file():
        from backend.dataset_catalog import historical_report_bytes
        data=historical_report_bytes(path)
        if data is None:raise FileNotFoundError(path)
        return data
    return path.read_bytes()


def digest(path):
    if Path(path).name.endswith('-t3200-reciprocal-wall.json'):
        return hashlib.sha256(registered_input(path)).hexdigest()
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def key(mesh,role,scale=1):
    if mesh==28 and (role not in ('bottom-reference','top-reference','plus-half') or scale!=1):
        raise ValueError('The finer independent ring has one registered duration and geometry.')
    if mesh not in (20,24,28) or role not in ROLES or scale not in (1,2):
        raise ValueError('Outside registered loaded-ring controls.')
    if 'reference' in role and scale!=1:raise ValueError('Reference interval is fixed.')
    return f'r{mesh}-{role}-t{scale}'


def archive(mesh):
    path=ROOT/f'docs/verification/v014-ring3d-lumerical-r{mesh}-t3200-reciprocal-wall.json'
    return json.loads(registered_input(path)),path


def configuration(mesh,role,scale=1):
    name=key(mesh,role,scale)
    if mesh==28:
        from scripts.ring_r28_geometry import configuration as finer_ring
        finer=finer_ring(role)
        finer["geometry"]["vertical_center_shift_cells"]=.5
        return finer
    original,path=archive(mesh)
    g=dict(original['physical_model'],ring_x_shift_cells=SHIFTS[role],pulse_end_um_c=12/.14)
    if role=='top-reference':
        # Move the incident and right sampling planes together onto the upper bus.
        g['ports']=[g['ports'][i] for i in (2,3,0,1)]
    return dict(name=name,role=role,geometry=g,duration_um_c=(150. if 'reference' in role else 3200.*scale),
                archive=path.name,archive_sha256=digest(path),protocol_sha256=digest(PROTOCOL))


def read(data,name):
    f=data/(name+'.json');p=data/(name+'.npz')
    m=json.loads(f.read_bytes())
    if digest(p)!=m['arrays_sha256']:raise ValueError('Corrupt loaded-ring native acquisition '+name)
    if m.get('identity_errors'):raise ValueError('Unqualified native acquisition '+name+': '+str(m['identity_errors']))
    return m,p


def run(mesh,role,scale,data,memory_plan):
    from backend.adapters.fdtdx_ports_adapter import _ports_runtime
    from scripts.calibrate_loaded_ring3d import fingerprint,stage
    from scripts.curved_ring_coupler import tempfile_file
    from scripts.profile_ring_wall_memory import memory
    from scripts.reciprocal_ring_wall import fresh_admission,worker_hashes
    from scripts.ring_stage_provenance import fingerprint as worker_identity,public_fingerprint
    t0=time.monotonic();cfg=configuration(mesh,role,scale);name=cfg['name'];g=cfg['geometry']
    data.mkdir(parents=True,exist_ok=True);out=data/(name+'.json');raw_path=data/(name+'.npz')
    if not memory_plan.is_file():raise FileNotFoundError('A freshly observed memory plan is required.')
    used,free,total=memory()
    runtime=_ports_runtime('gpu');target=runtime[-1]
    if target.platform!='gpu' or 'NVIDIA' not in target.device_kind:raise ValueError('Explicit GPU unavailable.')
    versions={k:importlib.metadata.version(k) for k in ('jax','jaxlib','fdtdx','scipy','numpy','tidy3d')}
    provenance,ok=worker_identity(ROOT,runtime,versions)
    if not ok:raise ValueError('Cannot verify the GPU installation.')
    provenance['source_files'].update(worker_hashes(ROOT))
    os.environ['PHOTONICS_RING_MEMORY_PLAN']=str(memory_plan.resolve())
    floor=json.loads(PROTOCOL.read_bytes())['resources'][f'historic_r{mesh}']['required_gpu_free_MiB']
    source_hashes={**provenance['source_files'],str(PROTOCOL):digest(PROTOCOL),
                   'scripts/loaded_ring_x_registration.py':digest(__file__)}
    if out.exists():
        receipt,_=read(data,name)
        if receipt['config']!=cfg or receipt['numerical_sources']!=source_hashes:
            raise ValueError('Existing checkout or configuration differs from saved loaded-ring acquisition.')
        return receipt
    if raw_path.exists():raise FileExistsError('Native fields without a receipt: '+str(raw_path))
    if free<floor:raise MemoryError(f'{free} MiB free vs {floor:.2f} historical minimum; preserve pending case.')
    admission=fresh_admission(ROOT,g,target,provenance)
    if admission['available_at_launch_mib']<floor:
        raise MemoryError('Historical GPU reserve is unavailable after native runtime initialization.')
    conventional=archive(mesh)[0]['stages']['reference' if 'reference' in role else 'device']
    frozen=None;lower_meta=None
    if 'reference' not in role:
        lower_meta,prior=read(data,key(mesh,'bottom-reference'))
        with np.load(prior,allow_pickle=False) as a:frozen={k:a[k] for k in SOURCE_KEYS}
    try:
        field,info=stage(runtime,g,cfg['duration_um_c'],'reference' in role,frozen)
    except Exception as exc:
        partial=getattr(exc,'native_performance',None)
        diagnostic=data/(name+'-'+str(time.time_ns())+'.failed.json')
        with diagnostic.open('x') as f:
            json.dump({'config':cfg,'reason':str(exc),'performance':partial,'wall_s':time.monotonic()-t0,
                       'pre_run_memory_MiB':[used,free,total],'numerical_sources':source_hashes},f,indent=2)
        raise
    errors=[]
    if info.get('source_switch_end_um_c')!=g['pulse_end_um_c'] or info.get('ring_x_shift_cells')!=SHIFTS[role]:
        errors.append('The native worker did not acknowledge the registered source/position.')
    if role in ('zero','top-reference','bottom-reference') and info['material_sha256']!=conventional['material_sha256']:
        errors.append('Canonical unshifted material differs from archived native material.')
    if (role!='top-reference' and (info['source_E_sha256']!=conventional['source_E_sha256'] or
            info['source_H_sha256']!=conventional['source_H_sha256'])):
        errors.append('Registered source differs from the archive at identical material and aperture.')
    if frozen:
        errors.extend('Frozen source mismatch: '+k for k in SOURCE_KEYS if not np.array_equal(field[k],frozen[k]))
    if scale==1 and info['time_steps']!=conventional['time_steps']:
        errors.append('Native integration interval differs from archive.')
    allocator=target.memory_stats() or {}
    with tempfile_file(raw_path,'wb') as f:np.savez_compressed(f,**field)
    basis_hashes={k:fingerprint(v) for k,v in field.items() if k.startswith(('basis_E_','basis_H_'))}
    receipt={'schema':1,'config':cfg,'source_reference_id':None if lower_meta is None else lower_meta['native']['performance']['acquisition_id'],
        'pre_run_device_memory_MiB':{'used':used,'free':free,'total':total},'fresh_memory_admission':admission,
        'fresh_memory_plan_sha256':digest(memory_plan),'jax_after_allocator_bytes':{k:int(v) for k,v in allocator.items() if 'bytes' in k and isinstance(v,(int,np.integer))},
        'numerical_sources':source_hashes,'versions':versions,'public_worker_identity':public_fingerprint(provenance),'native':info,
        'source_and_offsets_sha256':{k:fingerprint(field[k]) for k in SOURCE_KEYS},'basis_sha256':basis_hashes,'identity_errors':errors,
        'native_port_planes_x_um':[(p[0]-g['shape'][0]/2)/mesh for p in g['ports']],
        'field_sample_count':len(field['time_um_c']),'wall_s_through_field_export':time.monotonic()-t0,'arrays_sha256':digest(raw_path)}
    with tempfile_file(out,'w') as f:json.dump(receipt,f,indent=2,allow_nan=False)
    if errors:raise ValueError('Measured and retained native identity failure: '+str(errors))
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mesh',type=int,choices=(20,24),required=True);p.add_argument('--role',choices=ROLES,required=True)
    p.add_argument('--scale',type=int,choices=(1,2),default=1);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--memory-plan',type=Path,required=True);a=p.parse_args()
    m=run(a.mesh,a.role,a.scale,a.data,a.memory_plan)
    print(m['native']['device_name'],m['native']['performance'],flush=True)
