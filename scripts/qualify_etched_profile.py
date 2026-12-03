"""Acquire finite fabricated coupons from a real, locally imported mask with a frozen worker and explicit CPU."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
import time
from qualify_fabricated_circuit import ROOT,freeze,load,save,sha

PROTOCOL=ROOT/'docs/verification/etched-profile-protocol.json'
DIGEST='a1aa8dab56fd53707c7d35046953289ba0f1c0247d833fcf24c731e312b9ca17'


def single_worker(state):
    from backend.runtime import interpreter
    native=Path(interpreter('meep','cpu')).resolve()
    state.mkdir(parents=True,exist_ok=True)
    wrapper=state/'meep-one-thread'
    script=('#!/bin/sh\nexport OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\nexec '
            +shlex.quote(str(native))+' "$@"\n')
    if not wrapper.exists():
        with wrapper.open('x') as f:f.write(script)
        wrapper.chmod(0o700)
    elif wrapper.read_text()!=script:raise ValueError('The recorded single-thread native Python differs.')
    os.environ.update(MEEP_PYTHON=str(wrapper),OMP_THREAD_LIMIT='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    return str(native)


def acquisition(state):
    state.mkdir(parents=True,exist_ok=True);source=freeze(state);sys.path.insert(0,str(source))
    from backend.etch_profile import example_profile,recipe_from_import,profile_project
    from backend.runtime import interpreter
    from backend.gds_worker import dispatch
    native=single_worker(state)
    os.environ['ISOPHOTONIX_GDS_PYTHON']=interpreter('fdtdx','cpu')
    os.environ['ISOPHOTONIX_DATA_DIR']=str(state)
    from backend.app import app,manager
    from fastapi.testclient import TestClient
    assert manager.directory.resolve()==state/'runs'
    recipe=example_profile()
    stack={'schema':'isophotonix-process','schema_version':1,'layers':[{'name':'Protected top mask','layer':11,'datatype':0,
        'material':recipe['material'],'z_min_um':0.,'z_max_um':.4}]}
    scene={'schema':'isophotonix-geometry','schema_version':2,'units':'um','name':'Protected 625 nm rail mask','mode':'draft-3d',
           'domain':{'x':3.,'y':2.,'z':2.},'objects':[dict(id='mask1',name='Protected rail',kind='box',visible=True,
           position=dict(x=0.,y=0.,z=.2),size=dict(x=2.,y=.625,z=.4),rotation_deg=0.,radius=.1,inner_radius=.05,
           material_id=recipe['material']['id'],refractive_index=3.48)],'materials':[recipe['material']],'components':[]}
    mask=state/'rail.gds';process=state/'stack.json'
    if not mask.exists():
        exported=dispatch('export',{'geometry':scene,'process':stack,'hierarchy':None})
        with mask.open('xb') as f:f.write(base64.b64decode(exported['gds_base64'],validate=True))
        save(process,stack)
    imported=dispatch('import',dict(gds_base64=base64.b64encode(mask.read_bytes()).decode(),process=stack))
    imported['report']['gds_sha256']=sha(mask)
    base=recipe_from_import(imported,recipe)
    save(state/'mask-lineage.json',{**base['mask_provenance'],'import_report':imported['report']})
    from backend.etch_profile import build_profile
    for angle in load(PROTOCOL)['fixed']['sidewall_angles_deg']:
        save(state/f'geometry-a{angle}.json',build_profile({**base['recipe'],'sidewall_angle_deg':float(angle)})['geometry'])
    with TestClient(app) as client:
        for angle,r in ((0,24),(15,24),(15,32)):
            name=f'a{angle}-r{r}';p=profile_project({**base['recipe'],'sidewall_angle_deg':float(angle)},target='meep/cpu',resolution=r)
            marker=state/(name+'.json')
            if marker.exists():job=load(marker)['job']
            else:
                accepted=client.post('/api/projects/field-1/jobs',json=p['project'])
                if not accepted.is_success:raise ValueError(accepted.text)
                job=accepted.json()['id'];save(marker,{'job':job,'profile':p['report'],'recipe':p['recipe']})
            print('etched-profile',name,job,p['estimate']['grid'],p['estimate']['estimated_steps'],flush=True)
            for _ in range(1600):
                row=client.get('/api/jobs/'+job).json()
                if row['status']=='completed':break
                if row['status'] not in ('running','queued'):raise ValueError((row['status'],row['error'],row.get('logs','')[-500:]))
                time.sleep(.5)
            else:raise TimeoutError(job)
            folder=state/'runs'/job
            if load(folder/'project.json')!=p['project']:raise ValueError('Stored canonical project differs.')
            passport=client.get('/api/jobs/'+job+'/passport')
            if not passport.is_success:raise ValueError(passport.text)
            save(state/(name+'-hashes.json'),{'job':job,'actual_device':row['result']['actual_device'],
                'native_python_version':row['result']['versions'].get('python'),'worker_wall_seconds':row['elapsed_s'],
                'cpu_affinity_count':len(os.sched_getaffinity(0)),'threads_per_worker':1,
                'config_sha256':sha(folder/'config.json'),'arrays_sha256':sha(folder/'arrays.npz'),'project_sha256':sha(folder/'project.json'),
                'implementation_sha256':sha(folder/'implementation.zip')})


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--state',type=Path,required=True);args=ap.parse_args()
    if sha(PROTOCOL)!=DIGEST:raise ValueError('The registered etched-profile protocol changed.')
    acquisition(args.state.resolve())
