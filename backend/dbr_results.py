"""Replay the stored positive decay, source-free energy and intrinsic/escape accounting."""
import json
import math
import hashlib
from pathlib import Path
import numpy as np

from .cavity_loss import measure_window
from .dbr_cavity import outgoing_pole,compile_scene

WINDOWS=((15,55),(25,75),(35,90))


def analyze_dbr(raw,config):
    cfg=compile_scene(config);ref=outgoing_pole(cfg);windows=[];reasons=[]
    for lo,hi in WINDOWS:
        try:windows.append(measure_window(raw,lo,hi))
        except ValueError as err:reasons.append(f'{lo}–{hi} µm/c window: {err}')
    if len(windows)==3:
        w=windows[1];q=[r['q'] for r in windows]
        if abs(w['frequency_per_um']/ref['frequency_per_um']-1)>.01:reasons.append('pole frequency differs from independent transfer matrix')
        if abs(w['q']/ref['q']-1)>.05:reasons.append('loaded Q differs from independent transfer matrix')
        if (max(q)-min(q))/w['q']>.025:reasons.append('decay estimate changes across source-free windows')
        if any(r['boundary_balance_relative']>.05 for r in windows):reasons.append('measured energy and net outward power do not close')
        if any(r['poynting_vs_pole_rate_relative']>.05 for r in windows):reasons.append('sum of partial rates differs from free-field decay')
        if any(r['single_pole_probe_relative_residual']>.02 for r in windows):reasons.append('one decaying mode does not reproduce the observed probe')
    return {'qualified':not reasons,'reasons':reasons,'windows':windows,'reference':ref,'left_pairs':cfg['left_pairs'],
            'right_pairs':cfg['right_pairs'],'planes_z_um':cfg['planes_z_um'],'energy_rate_units':'per µm/c',
            'convention':'Positive kappa is the energy decay rate. The amplitude decay is kappa/2. Q = omega/kappa.',
            'limitations':'Normal-incidence longitudinal DBR with no lateral degrees of freedom. Core conductivity is a narrow-band material input. Mode lifetime and branching ratios refer to the stated observation planes.'}


def validate_dbr_arrays(output,config,metadata=None):
    file_path=Path(output)/'arrays.npz'
    if metadata and metadata.get('arrays_sha256') and hashlib.sha256(file_path.read_bytes()).hexdigest()!=metadata['arrays_sha256']:
        raise ValueError('The recorded native cavity arrays checksum changed.')
    with np.load(file_path,allow_pickle=False) as file:a=dict(file)
    required={'field','epsilon','z_um','time_um_c','time_after_source_um_c','probe_ex','energy','escape_front','escape_rear','absorbed_core'}
    if not required<=a.keys() or any(not np.isfinite(v).all() for v in a.values()):
        raise ValueError('Incomplete or nonfinite native DBR record.')
    t=a['time_um_c'];z=a['z_um']
    if (z.ndim!=1 or len(z)!=6*config['resolution'] or a['field'].shape!=z.shape or a['epsilon'].shape!=z.shape
            or not np.all(np.diff(z)>0) or not np.any(a['field']) or t.ndim!=1 or not np.all(np.diff(t)>0)
            or any(a[k].shape!=t.shape for k in required-{'field','epsilon','z_um'})
            or not np.allclose(t-a['time_after_source_um_c'],t[0]-a['time_after_source_um_c'][0],rtol=0,atol=1e-8)):
        raise ValueError('Invalid physical field or temporal coordinates in the DBR result.')
    return a


def matches_record(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(matches_record(v,b[k]) for k,v in a.items())
    if isinstance(a,(tuple,list)):
        return isinstance(b,(tuple,list)) and len(a)==len(b) and all(matches_record(x,y) for x,y in zip(a,b))
    if isinstance(a,(bool,str)) or a is None:return a==b
    return type(b) in (int,float) and math.isclose(float(a),b,rel_tol=1e-8,abs_tol=1e-12)


def response(output,expected_config=None):
    output=Path(output);meta=json.loads((output/'metadata.json').read_bytes());cfg=meta['config']
    persisted=json.loads((output/'config.json').read_bytes())
    if cfg!=persisted or (expected_config is not None and cfg!=expected_config):
        raise ValueError('Cavity spectrum and configuration refer to different physical studies.')
    a=validate_dbr_arrays(output,cfg,meta);audit=analyze_dbr(a,cfg)
    if not matches_record(audit,meta['loss_accounting']):raise ValueError('Saved loss accounting disagrees with its measured native traces.')
    extra={}
    if cfg.get('active_model'):
        if audit['qualified']:
            from .laser_rates import validate_rate_arrays
            extra['active_model']={'qualified':True,**validate_rate_arrays(a,cfg['active_model'],audit,meta['active_model'])}
        else:
            if any(k.startswith('rate_') for k in a):raise ValueError('Active output was generated for an unqualified passive cavity.')
            extra['active_model']={'qualified':False,'reasons':audit['reasons']}
    return {**extra,**audit,'metadata':meta,'time_after_source_um_c':a['time_after_source_um_c'].tolist(),
        'probe_ex':a['probe_ex'].tolist(),'electromagnetic_energy':a['energy'].tolist(),
        'escape_front':a['escape_front'].tolist(),'escape_rear':a['escape_rear'].tolist(),'absorption_core':a['absorbed_core'].tolist(),
        'field_profile':{'z_um':a['z_um'].tolist(),'ex':a['field'].tolist(),'epsilon':a['epsilon'].tolist(),'time_fs':meta['actual_duration_fs']}}
