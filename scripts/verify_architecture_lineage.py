"""Verify existing physical results and compare old and current offline/HTTP identity checks using local copies."""
import argparse
import collections
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
from unittest.mock import patch
import zipfile
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.project import normalize_project
from backend.passport import _project_file
from backend.study3d import parse_study
from backend.solver_environment import native_target_matches
from backend.sweep_api import sweep_router
from backend.sweep_results import records
from backend.sweep_export import sweep_archive


def load(path):return json.loads(path.read_bytes())
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def inventory(roots):
    cases=collections.Counter();gates=collections.Counter();differences=[];historical=[];pairs=collections.Counter()
    for root in roots:
        files=root.glob('*/metadata.json' if root.name=='runs' else '**/runs/*/metadata.json')
        for file in sorted(files):
            cfgfile=file.with_name('config.json')
            if not cfgfile.is_file():continue
            cfg,meta=load(cfgfile),load(file)
            case=' / '.join([cfg.get('study_type','slab'),cfg['solver'],cfg['device']])
            cases[case]+=1
            if not native_target_matches(cfg,meta) or meta.get('config')!=cfg:
                differences.append({'case':case,'job':file.parent.name,'reason':'native target or metadata/config discrepancy'});continue
            gates['recorded_worker_target_and_snapshot_match']+=1
            try:parsed=parse_study(cfg).model_dump(by_alias=True)
            except ValueError as e:
                differences.append({'case':case,'job':file.parent.name,'reason':str(e)[:160]});continue
            gate='native_settings_identical' if parsed==cfg else 'native_settings_normalized'
            gates[gate]+=1
            if parsed!=cfg:pairs[case+' / added: '+','.join(sorted(set(parsed)-set(cfg)))]+=1
            project=file.with_name('project.json');job=file.with_name('job.json')
            if not project.exists() or not job.exists():continue
            try:
                origin=load(job)['project']
                if hashlib.sha256(project.read_bytes()).hexdigest()!=origin['sha256']:
                    raise ValueError('Project SHA-256 mismatch')
                compiled=normalize_project(load(project)).compile(origin['study_id']).model_dump(by_alias=True)
                if compiled==cfg:gates['canonical_project_compiles_exactly']+=1
                elif compiled==parsed:gates['canonical_project_compiles_with_normalized_defaults']+=1
                else:
                    _project_file(file.parent,origin,cfg)
                    gates['canonical_project_exact_historical_compiler']+=1
                    from backend.app import app
                    source_job=load(job)
                    view=SimpleNamespace(directory=file.parent.parent,get=lambda key:source_job.copy())
                    with tempfile.TemporaryDirectory() as temporary,patch('backend.app.manager',view),patch.dict(os.environ,{'ISOPHOTONIX_DATA_DIR':temporary}):
                        client=TestClient(app)
                        result=client.get('/api/jobs/'+source_job['id']+'/reproduce')
                        if result.status_code!=200:raise ValueError('HTTP export rejected historical run: '+result.text[:100])
                        with zipfile.ZipFile(__import__('io').BytesIO(result.content)) as bundle:
                            saved=json.loads(bundle.read('config.json'))
                            if saved!=cfg:raise ValueError('Restored export changed the historical native geometry.')
                            if bundle.read('reference/arrays.npz')!=file.with_name('arrays.npz').read_bytes():raise ValueError('Historical archive changed the native fields.')
                        historical.append({'job':source_job['id'],'export_http_status':result.status_code,
                            'arrays_sha256':sha(file.with_name('arrays.npz')),'native_config_sha256':sha(cfgfile),
                            'original_first_layer':cfg['layers'][0],'current_first_layer':compiled['layers'][0],
                            'native_configuration_and_raw_fields_preserved':True})
            except (ValueError,KeyError,TypeError) as e:
                differences.append({'case':case,'job':file.parent.name,'reason':str(e)[:140]})
    return {'native_job_records':sum(cases.values()),'study_solver_device_combinations':dict(sorted(cases.items())),
            'gates':dict(gates),'normalized_native_formats':dict(pairs),'historical_box_stack_restorations':historical,'unresolved':differences}


def controller(path):
    spec=importlib.util.spec_from_file_location('isolated_reproduction_audit',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def sweep(state,request_id,old_archive):
    jobs={p.parent.name:load(p) for p in (state/'runs').glob('*/job.json')}
    manager=SimpleNamespace(lock=threading.RLock(),jobs=jobs,directory=state/'runs')
    app=FastAPI();app.include_router(sweep_router(manager,None,None))
    path='/api/analysis/project-sweeps/'+request_id
    with TestClient(app) as client:
        data=client.get(path);data.raise_for_status();base=data.json()
        audit={'registered_plan':base['plan_sha256'],'archived_case_count':base['count'],'live_report_completed':base['complete'],
             'physical_direction':'transmission','signed_order':0,'live_valid_native_bins':sum(sum(v['valid'] for v in c['samples']) for c in base['cases'])}
        j=manager.jobs[base['cases'][0]['job_id']];ticket=j['queue']['sweep_request'];saved=ticket['coordinates']
        ticket['coordinates']=[saved[0]+.125,*saved[1:]]
        altered=client.get(path);audit['incorrect_physical_coordinate_http_status']=altered.status_code
        audit['incorrect_coordinate_error']=altered.json()['detail'];ticket['coordinates']=saved
    rows=records(manager,request_id)
    with tempfile.TemporaryDirectory(prefix='isophotonix-architecture-review-') as tmp:
        d=Path(tmp);fresh=d/'fresh.zip'
        with fresh.open('xb') as out:sweep_archive(manager.directory,rows,out)
        audit['fresh_verified_export_sha256']=sha(fresh);audit['previous_export_sha256']=sha(old_archive)
        for label,bundle in [('previous',old_archive),('current',fresh)]:
            work=d/label
            with zipfile.ZipFile(bundle) as z:z.extractall(work)
            if label=='current':
                proc=subprocess.run([sys.executable,'sweep.py','--case','0','--output','recomputed'],cwd=work,capture_output=True,timeout=180)
                if proc.returncode:raise ValueError(proc.stderr.decode(errors='replace')[-1200:])
                row=load(work/'recomputed/summary.json')[0]
                audit['normal_sweep_python_replay']=row['reproduction']
            original=load(work/'sweep.json');bad=copy.deepcopy(original)
            bad['cases'][0]['coordinates'][0]+=.125
            (work/'sweep.json').write_text(json.dumps(bad))
            proc=subprocess.run([sys.executable,'sweep.py','--restore-only','--case','0','--output','wrong-label'],cwd=work,capture_output=True)
            audit[label+'_accepted_mislabeled_case']=proc.returncode==0
            (work/'sweep.json').write_text(json.dumps(original))
            subprocess.run([sys.executable,'sweep.py','--restore-only','--case','0','--output','restored'],cwd=work,capture_output=True,check=True)
            folder=work/'restored/case-00'
            actual=work/'audit-output';shutil.copytree(folder/'reference',actual)
            meta=load(actual/'metadata.json')
            # Numerical arrays match exactly. Only the physical settings in the output metadata change.
            meta['config']['incidence_deg']+=.125
            (actual/'metadata.json').write_text(json.dumps(meta))
            runtime=controller(folder/'workbench_runtime.py')
            report=runtime.compare_results(actual)
            audit[label+'_mismatched_metadata']={'accepted':report['passed'],'arrays_exact':report['all_arrays_exact'],
                    'physical_results_passed':report['physical_results_passed']}
    audit['passed']=(audit['live_report_completed'] and audit['incorrect_physical_coordinate_http_status']==409 and
        all(audit['normal_sweep_python_replay'].values()) and audit['previous_accepted_mislabeled_case'] and
        not audit['current_accepted_mislabeled_case'] and audit['previous_mismatched_metadata']['accepted'] and
        not audit['current_mismatched_metadata']['accepted'])
    return audit


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--inventory',type=Path,nargs='+',required=True)
    ap.add_argument('--sweep-state',type=Path,required=True);ap.add_argument('--request-id',required=True)
    ap.add_argument('--previous-export',type=Path,required=True);ap.add_argument('--receipt',type=Path,required=True)
    args=ap.parse_args();report={'schema':'isophotonix-native-architecture-lineage-audit','version':1,
        'scope':'Read-only inventory of local native jobs and canonical projects. Negative controls alter copies of actual measured results, and live negative HTTP tests use an isolated in-memory manager view.',
        'archive_inventory':inventory(args.inventory),'measured_sweep':sweep(args.sweep_state,args.request_id,args.previous_export)}
    with args.receipt.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print('Inventory',report['archive_inventory']['native_job_records'],'unresolved',len(report['archive_inventory']['unresolved']),'Sweep passed',report['measured_sweep']['passed'])
