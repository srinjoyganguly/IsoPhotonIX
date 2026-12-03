"""Verify finite uniaxial projects in an isolated source snapshot and run the registered vector slab."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from qualify_fabricated_circuit import ROOT,freeze,load,save,sha

PROTOCOL=ROOT/'docs/verification/uniaxial-material-protocol.json'
PROTOCOL_SHA='d70b80fe0e64ee04a085793f7ed0291fcfbede9ce6049eb75158684a91bc3e22'


def prepare(state):
    state.mkdir(parents=True,exist_ok=True)
    worker=freeze(state)
    sources=[ROOT/'scripts/measure_uniaxial_slab.py',PROTOCOL]
    for original in sources:
        target=worker/original.relative_to(ROOT)
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            with target.open('xb') as out:out.write(original.read_bytes())
        if sha(target)!=sha(original):raise ValueError('Frozen qualification support changed.')
    save(state/'inputs.json',{'protocol_sha256':sha(PROTOCOL),'backend_manifest_sha256':sha(state/'runtime-source.json'),
        'slab_driver_sha256':sha(sources[0])})
    return worker


def acquire_finite(state):
    worker=prepare(state);sys.path.insert(0,str(worker))
    from backend.runtime import interpreter
    os.environ['MEEP_PYTHON']=str(Path(interpreter('meep','cpu')).absolute())
    os.environ['ISOPHOTONIX_DATA_DIR']=str(state)
    from backend.app import app,manager
    from fastapi.testclient import TestClient
    assert manager.directory.resolve()==state/'runs'
    with TestClient(app) as client:
        response=client.get('/api/materials/uniaxial-layout/example');response.raise_for_status()
        starter=response.json()
        for case in ('guide-r24','isotropic-r24'):
            project=copy.deepcopy(starter)
            if case=='isotropic-r24':
                project['name']='Matched isotropic principal-index control'
                for mat in project['geometry']['materials']:mat['n_extraordinary']=mat['n_ordinary']
            link=state/(case+'.json')
            if link.exists():job=load(link)['job']
            else:
                reply=client.post('/api/projects/field-1/jobs',json=project);reply.raise_for_status()
                job=reply.json()['id'];save(link,{'case':case,'job':job})
            print(case,job,flush=True)
            for _ in range(360):
                status=client.get('/api/jobs/'+job).json()['status']
                if status=='completed':break
                if status not in ('running','queued'):raise RuntimeError((job,status))
                time.sleep(1)
            else:raise TimeoutError(job)
            probe=client.get('/api/jobs/'+job+'/layout-probe');probe.raise_for_status()
            source=state/'runs'/job
            assert load(source/'project.json')==project
            save(state/(case+'-probe.json'),probe.json())


def summarize(state,receipt):
    import numpy as np
    result={'schema':'isophotonix-finite-uniaxial-qualification','schema_version':1,'protocol_sha256':sha(PROTOCOL),'cases':{}}
    traces={}
    for case in ('guide-r24','isotropic-r24'):
        job=load(state/(case+'.json'))['job'];directory=state/'runs'/job
        meta=load(directory/'metadata.json');doc=load(directory/'project.json');probe=load(state/(case+'-probe.json'))
        with np.load(directory/'arrays.npz',allow_pickle=False) as data:
            trace=data['probe_electric'];traces[case]=trace.copy();peaks=abs(trace).max(axis=0)
            all_fields=np.isfinite(data['fields']).all()
            hashes={key:hashlib.sha256(data[key].tobytes()).hexdigest() for key in ('design_object_labels','probe_electric','fields','tensor_native_inverse_xyz')}
            assert np.array_equal(probe['electric'],trace)
        records=probe['dielectric_tensors']
        ok=(meta['actual_device']=='CPU' and bool(all_fields) and len(records)==2 and all(r['homogeneous_cells']>0 and
            r['maximum_inverse_error']<=1e-7 for r in records) and float(max(peaks[0],peaks[2])/peaks[1])>=.001)
        result['cases'][case]={'job':job,'passed':ok,'project_sha256':sha(directory/'project.json'),'config_sha256':sha(directory/'config.json'),
            'job_source_sha256':sha(directory/'implementation.zip'),'arrays_sha256':sha(directory/'arrays.npz'),
            'target':meta['actual_device'],'versions':meta['versions'],'grid_xyz':meta['grid_shape'],'cells':int(np.prod(meta['grid_shape'])),
            'steps':meta['time_steps'],'native_cuboids':meta['geometry_translation']['native_cuboids'],'seconds':meta['timings'],
            'probe_coordinates_um':probe['position_um'],'sample_count':len(trace),'probe_peak_Ex_Ey_Ez':peaks.tolist(),
            'cross_to_driven_peak_ratio':float(max(peaks[0],peaks[2])/peaks[1]),'bulk_scalar_dielectric':meta['material_grid_check'],
            'constitutive_rows':records,'data_checksums':hashes}
    assert result['cases']['guide-r24']['data_checksums']['design_object_labels']==result['cases']['isotropic-r24']['data_checksums']['design_object_labels']
    result['supplemental_relative_vector_probe_change']=float(np.linalg.norm(traces['guide-r24']-traces['isotropic-r24'])/np.linalg.norm(traces['isotropic-r24']))
    result['all_finite_gates_passed']=all(r['passed'] for r in result['cases'].values())
    save(receipt,result)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['prepare','finite','slab','analyze','replay'])
    ap.add_argument('--state',required=True,type=Path);ap.add_argument('--receipt',type=Path)
    args=ap.parse_args();state=args.state.resolve()
    if sha(PROTOCOL)!=PROTOCOL_SHA:raise ValueError('Registered scientific criteria changed.')
    if args.action=='prepare':prepare(state)
    elif args.action=='finite':acquire_finite(state)
    elif args.action=='slab':
        root=prepare(state)
        from backend.runtime import interpreter
        subprocess.run([interpreter('meep','cpu'),str(root/'scripts/measure_uniaxial_slab.py'),'--state',str(state/'slab'),
                       '--protocol',str(root/'docs/verification'/PROTOCOL.name)],cwd=root,check=True)
    elif args.action=='analyze':summarize(state,args.receipt)
    else:
        from verify_causal_film import replay
        replay(state,args.receipt,ROOT/'.local/notebook-qa/bin/python',case='uniaxial')
