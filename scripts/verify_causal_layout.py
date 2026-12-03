"""Qualify the actual finite-layout project and its independent periodic-film control."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import zipfile

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
PROTOCOL=ROOT/'docs/verification/causal-layout-protocol.json'
def digest(file):return hashlib.sha256(file.read_bytes()).hexdigest()


def bind(state):
    from backend.runtime import interpreter
    os.environ['MEEP_PYTHON']=str(interpreter('meep','cpu'))
    os.environ['ISOPHOTONIX_DATA_DIR']=str(state)
    from backend.app import app,manager
    from fastapi.testclient import TestClient
    if manager.directory.resolve()!=state/'runs':raise ValueError('Isolated run store not selected.')
    return TestClient(app)


def acquire(state):
    from backend.geometry_draft import evaluate_material
    state.mkdir(parents=True,exist_ok=True)
    registration=state/PROTOCOL.name
    if registration.is_file():
        if digest(registration)!=digest(PROTOCOL):raise ValueError('Pre-registered protocol was changed.')
    else:registration.write_bytes(PROTOCOL.read_bytes())
    with bind(state) as client:
        for case,res in [('guide-r16',16),('guide-r24',24),('weak-r24',24)]:
            project=client.get('/api/materials/causal-layout/example').json()
            project['studies'][0]['settings']['resolution']=res
            if case.startswith('weak'):
                for material in project['geometry']['materials']:
                    for pole in material['poles']:pole['delta_epsilon']=1e-8
                    for obj in project['geometry']['objects']:
                        if obj.get('material_id')==material['id']:
                            obj['refractive_index']=evaluate_material(material,material['reference_wavelength_um'])['n']
            receipt=state/(case+'.json')
            if receipt.exists():job=json.loads(receipt.read_bytes())['job']
            else:
                response=client.post('/api/projects/field-1/jobs',json=project);response.raise_for_status()
                job=response.json()['id'];receipt.write_text(json.dumps(dict(job=job,resolution=res)))
            print(case,job,flush=True)
            for _ in range(900):
                current=client.get('/api/jobs/'+job).json()
                if current['status']=='completed':break
                if current['status'] not in ('queued','running'):raise RuntimeError(current['error'])
                time.sleep(1)
            else:
                client.post('/api/jobs/'+job+'/cancel').raise_for_status()
                raise TimeoutError('Finite device exceeded measured job-time limit.')
            response=client.get('/api/jobs/'+job+'/layout-probe');response.raise_for_status()
            print('physical probe samples',len(response.json()['times_fs']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['acquire','analyze','replay'])
    parser.add_argument('--state',type=Path,required=True)
    parser.add_argument('--film-state',type=Path)
    parser.add_argument('--receipt',type=Path)
    parser.add_argument('--notebook-python',type=Path)
    args=parser.parse_args();state=args.state.resolve()
    if args.action=='acquire':acquire(state)
    elif args.action=='replay':
        from verify_causal_film import replay
        replay(state,args.receipt,args.notebook_python,case='layout')
    else:
        from analyze_causal_layout import analyze
        analyze(state,args.film_state.resolve(),args.receipt)

