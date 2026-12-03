"""Acquire registered independent open, lossy and wavelength-tracked full-vector mode controls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
import numpy as np
from backend.open_vector_modes import solve_vector_section

CORE=12.075663669334666**.5
CLAD=2.1249983698346497**.5


def acquire(root,key,guide,params):
    dest=root/key;dest.mkdir(exist_ok=True)
    arrays=dest/'fields.npz';marker=dest/'receipt.json'
    import scipy,sys
    fingerprint={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in
                 ('backend/open_vector_modes.py','scripts/measure_open_vector_modes.py')}
    inputs=dict(section=guide,params=params)
    if marker.is_file():
        row=json.loads(marker.read_bytes())
        if row['inputs']!=inputs or row.get('sources')!=fingerprint or hashlib.sha256(arrays.read_bytes()).hexdigest()!=row['array_sha256']:
            raise ValueError('Stored acquisition or native source has changed; choose a fresh capture directory.')
        return row
    t=perf_counter();modes=solve_vector_section(guide,**params);wall=perf_counter()-t
    np.savez_compressed(arrays,E=np.array([m['E'] for m in modes]),H=np.array([m['H'] for m in modes]),
                        eps=modes[0]['eps'],beta=np.array([m['beta'] for m in modes]))
    rows=[]
    for m in modes:
        power=.5*m['dA']*np.sum((m['E'][1]*m['H'][2].conj()-m['E'][2]*m['H'][1].conj()).real)
        rows.append(dict(n_eff=[m['n_eff'].real,m['n_eff'].imag],residual=m['residual'],
                         pml_fraction=m['pml_fraction'],Ez_fraction=m['transverse_Ez_fraction'],power=power))
    row=dict(inputs=inputs,modes=rows,sources=fingerprint,versions=dict(numpy=np.__version__,scipy=scipy.__version__,python=sys.version.split()[0]),array_sha256=hashlib.sha256(arrays.read_bytes()).hexdigest(),actual_cpu_wall_s=wall)
    marker.write_text(json.dumps(row,indent=2)+'\n');print(key,rows[0]['n_eff'],wall,flush=True)
    return row


def controls(root):
    root.mkdir(parents=True,exist_ok=True)
    uniform=dict(size_um=[None,None],index=[1.7,.002])
    fixed=dict(wavelength_um=1.55,background_index=[CLAD,0.],pml_um=.4,guess_index=1.80,mode_count=1)
    acquire(root,'uniform',uniform,fixed|dict(background_index=uniform['index'],span_um=[2.,2.],grid=[24,24],pml_um=0.,mode_count=2,guess_index=1.71))
    guide=dict(size_um=[.5,.22],index=[CORE,0.])
    for res,span,pml in [(28,3.,.4),(40,3.,.4),(28,3.5,.4),(28,3.,.55)]:
        n=round(res*span);params=fixed|dict(span_um=[span,span],grid=[n,n],pml_um=pml)
        for extinction in ((0.,.001) if span==3 and pml==.4 else (0.,)):
            key=f'r{res}-w{span}-p{pml}-k{extinction}'
            acquire(root,key,guide|{'index':[CORE,extinction]},params)
    for wavelength in [1.53,1.55,1.57]:
        acquire(root,f'track-{wavelength}',guide,fixed|dict(span_um=[3.,3.],grid=[72,72],wavelength_um=wavelength,guess_index=2.13,mode_count=3))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});controls(a.root)
