"""Acquire a prospective local scalar wave-optics campaign through canonical project job routes."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time
from qualify_fabricated_circuit import ROOT,freeze,load,save,sha

PROTOCOL=ROOT/'docs/verification/scalar-wave-protocol.json'
DIGEST='16ebf58b33ebe79e58c2b3f08e3babb851f83749b0e2bd1804731c2fbfd87ee0'


def config_for(kind,level,device):
    from backend.scalar_wave import example_wave
    c=example_wave('gaussian' if kind=='wrap' else kind).model_dump()
    c['device']=device
    if kind=='wrap':
        c['geometry']['domain'].update(x=16.,y=16.,z=500.);c.update(padding_factor=1,distances_um=[0.,400.])
    if level=='fine':
        c['points_x']*=2;c['points_y']*=2
    return c


def acquire_cases(state,device,case_configs):
    state.mkdir(parents=True,exist_ok=True)
    worker=freeze(state);sys.path.insert(0,str(worker))
    from backend.runtime import interpreter
    if device=='gpu':os.environ['FDTDX_PYTHON']=str(Path(interpreter('fdtdx','gpu')).absolute())
    os.environ['ISOPHOTONIX_WAVE_CPU_PYTHON']=str(Path(sys.executable).absolute())
    os.environ['ISOPHOTONIX_DATA_DIR']=str(state)
    from backend.app import app,manager
    from backend.project import normalize_project
    from fastapi.testclient import TestClient
    assert manager.directory.resolve()==state/'runs'
    with TestClient(app) as client:
        for case,config in case_configs():
            project=normalize_project(config).model_dump()
            config_reply=client.post('/api/projects/wave-1/config',json=project);config_reply.raise_for_status()
            if config_reply.json()!=config:raise ValueError('Canonical propagation settings changed.')
            marker=state/(case+'.json')
            if marker.exists():job=load(marker)['job']
            else:
                response=client.post('/api/projects/wave-1/jobs',json=project)
                if not response.is_success:raise ValueError(response.text)
                job=response.json()['id'];save(marker,{'job':job,'case':case})
            print('wave job',case,job,flush=True)
            for _ in range(150):
                row=client.get('/api/jobs/'+job).json()
                if row['status']=='completed':break
                if row['status'] not in ('running','queued'):raise RuntimeError((job,row['status'],row.get('error')))
                time.sleep(.4)
            else:raise TimeoutError(job)
            directory=state/'runs'/job
            if load(directory/'project.json')!=project:raise ValueError('Saved project differs from canonical submission.')
            data=client.get('/api/jobs/'+job+'/wave-optics',params={'plane':len(config['distances_um'])-1,'samples':64})
            if not data.is_success:raise ValueError(data.text)
            receipt=dict(job=job,raw_sha256=sha(directory/'arrays.npz'),config_sha256=sha(directory/'config.json'),
                project_sha256=sha(directory/'project.json'),source_sha256=sha(directory/'implementation.zip'),
                preview_axes=[len(data.json()['x_um']),len(data.json()['y_um'])],actual_device=data.json()['actual_device'])
            passport=client.get('/api/jobs/'+job+'/passport')
            if not passport.is_success:raise ValueError(passport.text)
            save(state/(case+'-interface.json'),receipt)


def acquire(state,device,only=None):
    def cases():
        for kind,level in [('gaussian','coarse'),('gaussian','fine'),('circle','coarse'),('circle','fine'),
                           ('slit','coarse'),('slit','fine'),('wrap','coarse')]:
            name=kind+'-'+level
            if not only or name in only:yield name+'-'+device,config_for(kind,level,device)
    acquire_cases(state,device,cases)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','gpu'],required=True);p.add_argument('--only',nargs='*')
    args=p.parse_args()
    if sha(PROTOCOL)!=DIGEST:raise ValueError('Registered scalar optics protocol changed.')
    acquire(args.state.resolve(),args.device,args.only)
