"""Replay the normal completed-project source bundle for a GDS-derived double gap."""
import argparse
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile

from qualify_fabricated_circuit import ROOT,load,save,sha


def elapsed_native(folder):
    from verify_project_modal import stage_timings
    metadata=load(folder/'metadata.json')
    return {'native_seconds':metadata['total_seconds'],'target':metadata['actual_device'],
            'stages':stage_timings(metadata),'spectrum_sha256':sha(folder/'sparameters.npz'),
            'field_sha256':sha(folder/'arrays.npz'),
            'implementation_sha256':metadata['implementation_snapshot']['sha256']}


def replay(state,output,controller):
    from backend.runtime import interpreter
    native=Path(interpreter('meep','cpu')).absolute()
    env={**os.environ,'MEEP_PYTHON':str(native),'ISOPHOTONIX_DATA_DIR':str(state),'MPLBACKEND':'Agg'}
    env.pop('PYTHONPATH',None)
    os.environ['ISOPHOTONIX_DATA_DIR']=str(state)
    os.environ['MEEP_PYTHON']=str(native)
    from backend.app import app,manager
    from fastapi.testclient import TestClient
    job=load(state/'short_pair/r16/submitted.json')['job']
    folder=state/'runs'/job
    slow=state/'native-replay'
    slow.mkdir(exist_ok=True)
    bundle=slow/'study-bundle.zip'
    if not bundle.exists():
        with TestClient(app) as client:
            assert manager.directory.resolve()==state/'runs'
            resp=client.get('/api/jobs/'+job+'/reproduce')
            resp.raise_for_status()
            with bundle.open('xb') as stream:stream.write(resp.content)
    records={}
    for kind in ('python','notebook'):
        marker=slow/(kind+'.json')
        if marker.exists():
            row=load(marker)
            assert row['bundle_sha256']==sha(bundle)
            records[kind]=row
            continue
        dest=slow/kind
        dest.mkdir()
        with zipfile.ZipFile(bundle) as archive:
            assert archive.read('project.json')==(folder/'project.json').read_bytes()
            assert json.loads(archive.read('config.json'))==load(folder/'config.json')
            archive.extractall(dest)
        started=time.perf_counter()
        command=([str(controller),'study.py','--output','rerun','--timeout','1500'] if kind=='python' else
                 [str(controller),str((ROOT/'scripts/verify_project_modal.py').resolve()),'_notebook','--state',str(dest),'--timeout','1500'])
        with (dest/'replay.log').open('x') as log:
            subprocess.run(command,cwd=dest,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1650,check=True)
        numerical=(dest/'rerun') if kind=='python' else next((dest/'output').glob('*/metadata.json')).parent
        row=elapsed_native(numerical)
        row.update(process_wall_seconds=time.perf_counter()-started,bundle_sha256=sha(bundle),audit_sha256=sha(numerical/'reproduction-check.json'))
        import numpy as np
        with np.load(folder/'sparameters.npz') as ref,np.load(numerical/'sparameters.npz') as actual:
            row['complex_s_max_abs']=float(abs(actual['s']-ref['s']).max())
            row['all_modal_arrays_bitwise']=all(np.array_equal(actual[k],ref[k]) for k in ref.files)
        with np.load(folder/'arrays.npz') as ref,np.load(numerical/'arrays.npz') as actual:
            row['all_volume_arrays_bitwise']=all(np.array_equal(actual[k],ref[k]) for k in ref.files)
        if kind=='notebook':
            book=dest/'executed-study.ipynb'
            cells=[c for c in load(book)['cells'] if c['cell_type']=='code']
            row.update(notebook_sha256=sha(book),code_cells=len(cells),all_cells_executed=all(c['execution_count'] is not None for c in cells))
        row['passed']=row['all_modal_arrays_bitwise'] and row['all_volume_arrays_bitwise']
        save(marker,row);records[kind]=row
    for kind,row in records.items():
        run=(slow/'python/rerun') if kind=='python' else next((slow/'notebook/output').glob('*/metadata.json')).parent
        audit=load(run/'reproduction-check.json')
        row['bitwise_replay_passed']=row.pop('passed')
        row['native_pointwise_check']={k:audit[k] for k in ('passed','physical_results_passed','all_arrays_pointwise_passed',
            'all_arrays_exact','rtol','atol','versions_match','recorded_implementation_preserved','actual_target_preserved')}
        import numpy as np
        with np.load(folder/'sparameters.npz') as ref,np.load(run/'sparameters.npz') as actual:
            s0=ref['s'];s1=actual['s']
            row['native_masks_identical']=all(np.array_equal(ref[k],actual[k]) for k in ('valid_bin','mode_valid'))
            row['maximum_absolute_power_difference']=float(np.abs(abs(s0)**2-abs(s1)**2).max())
            eligible=(abs(s0)**2>.02)&(abs(s1)**2>.02)
            row['maximum_eligible_phase_difference_rad']=float(np.abs(np.angle(s0*s1.conj()))[eligible].max())
    save(output,{'schema':'isophotonix-physical-mask-project-replay','schema_version':1,'job':job,
        'mask_sha256':sha(state/'short_pair/design.gds'),'project_sha256':sha(folder/'project.json'),
        'original':elapsed_native(folder),'replays':records})


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--state',required=True,type=Path)
    ap.add_argument('--receipt',required=True,type=Path)
    ap.add_argument('--controller',type=Path,default=ROOT/'.local/notebook-qa/bin/python')
    args=ap.parse_args();replay(args.state.resolve(),args.receipt,args.controller.absolute())
