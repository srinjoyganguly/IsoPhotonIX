"""Acquire registered rectangular-strip vector modes through ordinary local project submissions."""
import argparse
import os
from pathlib import Path
import sys
import time

from qualify_fabricated_circuit import ROOT, freeze, load, save, sha

PROTOCOL=ROOT/'docs/verification/strip-vector-modes-protocol.json'
DIGEST='657b7db450294df909e3e8b0b7e896317da653c259a628883ac63b2d25d649d1'


def cases():
    for family in ('quasi-TE','quasi-TM'):
        for mesh in (32,48,64,96):
            yield f'{family}-r{mesh}', family,mesh,3.,.5,.22
        yield f'{family}-r64-wide', family,64,4.,.5,.22
        yield f'{family}-r48-swapped', family,48,3.,.22,.5
    yield 'quasi-TM-r32-short-window','quasi-TM',32,1.4,.5,.22


def refinement_cases():
    for family in ('quasi-TE','quasi-TM'):
        for mesh in (128,160):
            yield f'{family}-r{mesh}',family,mesh,3.,.5,.22
        yield f'{family}-r160-swapped',family,160,3.,.22,.5


def run(state,refinement=False):
    if sha(PROTOCOL)!=DIGEST:
        raise ValueError('The native strip-mode registration changed.')
    if refinement and sha(PROTOCOL.with_name('strip-vector-modes-refinement-protocol.json'))!='e68a3803343631c69cc6a6dab3ef553911ec303c315a1d1cd09cda9ccdb52e2b':
        raise ValueError('Strip-mode refinement registration changed.')
    state.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(freeze(state)))
    from backend.solver_environment import solver_interpreter
    os.environ['MPB_PYTHON']=str(Path(solver_interpreter('mpb','cpu',ROOT)).absolute())
    os.environ['ISOPHOTONIX_DATA_DIR']=str(state)
    from backend.app import app,manager
    from backend.strip_modes import strip_project
    from backend.project import normalize_project
    from fastapi.testclient import TestClient
    if manager.directory.resolve()!=state/'runs':
        raise ValueError('The numerical strip-mode jobs require the isolated run store.')
    with TestClient(app) as client:
        for name,family,mesh,span,width,height in (refinement_cases() if refinement else cases()):
            starter=strip_project(family=family,resolution=mesh)
            config=starter.compile().model_dump()
            config['geometry']['domain'].update(y=span,z=span)
            config['geometry']['objects'][0]['size'].update(y=width,z=height)
            doc=normalize_project(config).model_dump();study=doc['studies'][0]['id']
            response=client.post('/api/projects/'+study+'/config',json=doc)
            if not response.is_success or response.json()!=config:
                raise ValueError(response.text[:280])
            marker=state/(name+'.json')
            if marker.exists():job=load(marker)['job']
            else:
                response=client.post('/api/projects/'+study+'/jobs',json=doc);response.raise_for_status()
                job=response.json()['id'];save(marker,{'case':name,'job':job})
            for _ in range(1200):
                r=client.get('/api/jobs/'+job).json()
                if r['status']=='completed':break
                if r['status'] not in ('running','queued'):raise ValueError((name,job,r['status'],r.get('error')))
                time.sleep(.3)
            else:raise TimeoutError(job)
            output=state/'runs'/job;meta=load(output/'metadata.json')
            if load(output/'project.json')!=doc or meta['config']!=config:
                raise ValueError('The immutable optical strip mode project differs from its source.')
            print(name,job,meta['metrics']['n_eff'],meta['metrics']['mode_area_um2'],meta['metrics']['qualification_reasons'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state',type=Path,required=True)
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    p.add_argument('--refinement',action='store_true')
    args=p.parse_args()
    run(args.state.resolve(),args.refinement)
