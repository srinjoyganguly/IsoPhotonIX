"""Execute the ordinary measured scalar-wave Python/notebook package and compare native complex arrays."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import zipfile
import numpy as np
from qualify_fabricated_circuit import ROOT,load,save,sha


def replay(state,case,output,attempt=1):
    from backend.runtime import interpreter
    gpu=case.endswith('-gpu');target='gpu' if gpu else 'cpu'
    if gpu:os.environ['FDTDX_PYTHON']=str(Path(interpreter('fdtdx','gpu')).absolute())
    controller=ROOT/'.local/notebook-qa/bin/python'
    os.environ['ISOPHOTONIX_WAVE_CPU_PYTHON']=str(controller)
    os.environ['ISOPHOTONIX_DATA_DIR']=str(state)
    from backend.app import app,manager
    from fastapi.testclient import TestClient
    assert manager.directory.resolve()==state/'runs'
    job=load(state/(case+'.json'))['job'];folder=state/'runs'/job
    with TestClient(app) as client:
        result=client.get('/api/jobs/'+job+'/export');result.raise_for_status()
        with zipfile.ZipFile(__import__('io').BytesIO(result.content)) as raw:
            if raw.read('arrays.npz')!=(folder/'arrays.npz').read_bytes():raise ValueError('Native arrays changed in user download.')
        r=client.get('/api/jobs/'+job+'/reproduce');r.raise_for_status();archive=r.content
    retained=state/(('portable-'+case) if attempt==1 else f'portable-{case}-attempt-{attempt}');retained.mkdir(exist_ok=True)
    bundle=retained/'study-bundle.zip'
    if not bundle.exists():
        with bundle.open('xb') as f:f.write(archive)
    by_kind={}
    for kind in ('python','notebook'):
        marker=retained/(kind+'.json')
        if marker.exists():by_kind[kind]=load(marker);continue
        with tempfile.TemporaryDirectory(prefix='isophotonix-wave-replay-') as scratch:
            work=Path(scratch)
            with zipfile.ZipFile(bundle) as z:
                if z.read('project.json')!=(folder/'project.json').read_bytes():raise ValueError('Portable project changed.')
                z.extractall(work)
            env={**os.environ,'MPLBACKEND':'Agg','JUPYTER_RUNTIME_DIR':str(work/'jupyter'),'MPLCONFIGDIR':str(work/'mpl'),
                 'IPYTHONDIR':str(work/'ipy'),'PATH':str(controller.parent)+os.pathsep+os.environ['PATH']}
            env.pop('PYTHONPATH',None)
            cmd=[controller,'study.py','--output','computed'] if kind=='python' else [controller,ROOT/'scripts/verify_project_modal.py','_notebook','--state',work,'--timeout','160']
            started=time.perf_counter();proc=subprocess.run(cmd,cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=210)
            if proc.returncode:raise ValueError(proc.stdout.decode(errors='replace')[-2600:])
            dest=work/'computed' if kind=='python' else next((work/'output').glob('*/metadata.json')).parent
            check=load(dest/'reproduction-check.json');meta=load(dest/'metadata.json');ref_meta=load(folder/'metadata.json')
            with np.load(folder/'arrays.npz') as reference,np.load(dest/'arrays.npz') as run:
                if set(reference.files)!=set(run.files):raise ValueError('Portable output array list changed.')
                error=float(np.max(abs(reference['field_complex']-run['field_complex']))/np.max(abs(reference['field_complex'])))
                exact={k:bool(np.array_equal(reference[k],run[k])) for k in reference.files}
            row={'source_bundle_sha256':sha(bundle),'reference_actual_device':ref_meta['actual_device'],'replay_actual_device':meta['actual_device'],
                 'native_versions':meta['versions'],'wall_seconds':time.perf_counter()-started,'timings':meta['timings'],
                 'relative_max_complex_difference':error,'bitwise_identical_arrays':exact,'native_audit':{k:check[k] for k in (
                     'all_arrays_exact','physical_results_passed','actual_target_preserved','versions_match','recorded_implementation_preserved')}}
            if kind=='notebook':
                book=work/'executed-study.ipynb';cells=[c for c in load(book)['cells'] if c['cell_type']=='code']
                row.update(executed_code_cells=len(cells),all_executed=all(c['execution_count'] is not None for c in cells),
                           plotted_field=any('image/png' in v.get('data',{}) for c in cells for v in c['outputs']))
                with (retained/'executed-study.ipynb').open('xb') as f:f.write(book.read_bytes())
            row['passed']=(error<=1e-9 and all(exact[k] for k in ('phase_valid','plane_qualified','x_um','y_um','distance_um')) and
                           check['physical_results_passed'] and check['actual_target_preserved'] and check['recorded_implementation_preserved'] and
                           (kind=='python' or row['all_executed'] and row['plotted_field']))
            save(marker,row);by_kind[kind]=row
    save(output,{'schema':'isophotonix-scalar-wave-native-replay-v1','job':job,'case':case,'target':target,
       'passed':all(r['passed'] for r in by_kind.values()),'executions':by_kind})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state',required=True,type=Path)
    p.add_argument('--attempt',type=int,choices=range(1,10),default=1);p.add_argument('--case',required=True);p.add_argument('--receipt',required=True,type=Path);args=p.parse_args()
    replay(args.state.resolve(),args.case,args.receipt.resolve(),args.attempt)
