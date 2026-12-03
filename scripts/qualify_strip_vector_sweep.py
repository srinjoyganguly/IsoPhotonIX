"""Run the predeclared real finite strip mesh, geometry and underconfined sweeps."""
import argparse
import json
import os
from pathlib import Path
import sys
import shutil
import time
from uuid import NAMESPACE_DNS,uuid5

from qualify_fabricated_circuit import ROOT,freeze,load,save,sha
PROTOCOL=ROOT/'docs/verification/strip-vector-sweep-protocol.json'
DIGEST='89f910715407146f1ca771da230e9dc8d1b34d1cc2b69a07890e5e46eda5de7f'


def run(state,out):
    if sha(PROTOCOL)!=DIGEST:raise ValueError('Strip sweep qualification changed.')
    state.mkdir(parents=True,exist_ok=True)
    snapshot=freeze(state)
    for name in ('LICENSE','CREDITS.md','docs/licenses/MPB-GPL-2.0.txt'):
        target=snapshot/name;target.parent.mkdir(exist_ok=True,parents=True)
        if not target.exists():shutil.copyfile(ROOT/name,target)
    sys.path.insert(0,str(snapshot))
    os.environ['ISOPHOTONIX_DATA_DIR']=str(state)
    os.environ['MPB_PYTHON']=str(ROOT/'.local/meep-conda/bin/python')
    from backend.strip_modes import strip_project
    from backend.project import normalize_project
    from backend.app import app,manager
    from fastapi.testclient import TestClient
    previous=load(ROOT/'docs/verification/strip-vector-modes.json')
    if manager.directory.resolve()!=state/'runs':raise ValueError('The normal app state cannot be used.')
    groups={};checks={}
    with TestClient(app) as client:
        for name in ('mesh','physical','unqualified'):
            family='quasi-TE' if name=='physical' else 'quasi-TM'
            c=strip_project(family=family,resolution=48).compile().model_dump()
            if name=='unqualified':c['geometry']['domain'].update(y=1.4,z=1.4)
            source=state/(name+'-project.json')
            if not source.exists():save(source,normalize_project(c).model_dump())
            document=normalize_project(load(source))
            study=document.studies[0].id
            axis=({'parameter':'size.y','objects':[c['core_object_id']],'values':[.47,.535]} if name=='physical'
                  else {'parameter':'resolution','objects':[],'values':[48,64,96] if name=='mesh' else [32,48]})
            request={'project':document.model_dump(),'axes':[axis]}
            if name!='physical':request['strip_mesh_limits']={'relative_neff':.005,'relative_area':.01}
            base='/api/projects/'+study+'/sweep/'
            rr=client.post(base+'plan',json=request);rr.raise_for_status();plan=rr.json()
            identity=str(uuid5(NAMESPACE_DNS,plan['plan_sha256']+'-native-qualification'))
            url='/api/analysis/project-sweeps/'+identity
            admitted=client.post(base+'queue?request_id='+identity,json=request);admitted.raise_for_status()
            repeat=client.post(base+'queue?request_id='+identity,json=request);repeat.raise_for_status()
            checks[name+'-idempotent']=([j['job_id'] for j in admitted.json()['jobs']]==[j['job_id'] for j in repeat.json()['jobs']])
            for _ in range(600):
                rr=client.get(url);rr.raise_for_status();report=rr.json()
                if report['complete']:break
                if any(row['status']=='failed' for row in report['cases']):raise ValueError(report['cases'])
                time.sleep(.5)
            else:raise TimeoutError(name)
            if plan['sampling']!=report['sampling'] or report['solver']!='mpb' or report['device']!='cpu':
                raise ValueError('Sweep physical target or predeclared limits differ.')
            retained=[]
            for row in report['cases']:
                folder=state/'runs'/row['job_id'];meta=load(folder/'metadata.json')
                retained.append({'job_id':row['job_id'],'coordinates':row['coordinates'],'config_sha256':row['config_sha256'],
                              'project_sha256':row['project_sha256'],'arrays_sha256':sha(folder/'arrays.npz'),
                              'runtime_sha256':sha(folder/'implementation.zip'),'actual_device':meta['actual_device'],
                              'native_timings':meta['timings'],'mode':row['mode']})
                if row['samples'] or row['channel'] is not None:raise ValueError('A modal area was assigned a power channel.')
            if name=='mesh':
                for item in retained:
                    m=item['mode'];prev=previous['cases'][f"quasi-TM-r{m['resolution']}"]['native_metrics']
                    checks[f"{name}-r{m['resolution']}-independent"]=m['qualified'] and abs(m['n_eff']-prev['n_eff'])<=1e-8 and abs(m['mode_area_um2']-prev['mode_area_um2'])<=1e-8
                checks['registered-failed-area']=([p['status'] for p in report['mesh_comparison']['pairs']]==['within limits','exceeds limits'] and report['mesh_comparison']['status']=='exceeds limits')
                dest=state/'measured-mesh.zip';bundle=client.get(url+'/reproduce');bundle.raise_for_status()
                if not dest.exists():
                    with dest.open('xb') as stream:stream.write(bundle.content)
            elif name=='physical':
                checks['width-monotonic-guided']=all(x['mode']['qualified'] for x in retained) and retained[1]['mode']['n_eff']>retained[0]['mode']['n_eff']+1e-4
                checks['physical-no-mesh-conclusion']=report['mesh_comparison'] is None
            else:
                checks['unqualified-distinct']=not any(x['mode']['qualified'] for x in retained) and all(p['status']=='inconclusive' and p['signed_relative_area'] is None for p in report['mesh_comparison']['pairs'])
            checks[name+'-power-objective-refused']=client.get(url+'/objective').status_code==422
            groups[name]={'request_id':identity,'plan_sha256':plan['plan_sha256'],'sampling':plan['sampling'],'source_axis':axis,
                          'cases':retained,'mesh_comparison':report['mesh_comparison']}
            print(name,checks,flush=True)
    result={'schema':'isophotonix-native-strip-vector-sweeps','version':1,'preregistration_sha256':DIGEST,
            'checks':checks,'passed':all(checks.values()),'sweeps':groups,'mesh_export_sha256':sha(state/'measured-mesh.zip')}
    save(out,result)
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});run(args.state.resolve(),args.output)
