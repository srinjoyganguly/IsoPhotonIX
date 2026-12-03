"""Import both homogeneous limits through the project service and exercise its completed-job export."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from scripts.qualify_fdfd_active_material import setup


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(state,native,worker,notebook,output):
    from scripts.replay_periodic_export import replay
    state=state.resolve();state.mkdir(parents=True,exist_ok=False)
    os.environ['ISOPHOTONIX_DATA_DIR']=str(state)
    os.environ['ISOPHOTONIX_FDFD_PYTHON']=str(worker.resolve())
    from backend.app import app,manager
    from fastapi.testclient import TestClient
    assert manager.directory.resolve()==state/'runs'
    def checked(resp):
        if resp.status_code//100!=2:raise ValueError(resp.text)
        return resp
    with TestClient(app) as client:
        cfgs=[setup(0.,8.,2.25,.37),setup(1.,2.25,8.,-.37)]
        projects=[checked(client.post('/api/projects/validate',json=c)).json() for c in cfgs]
        if projects[0]!=projects[1]:raise ValueError('Physically identical imported endpoints diverged.')
        project=projects[0];endpoint='/api/projects/'+project['studies'][0]['id']
        config=checked(client.post(endpoint+'/config',json=project)).json()
        layer=config['layers'][0]
        if (layer['fill'],layer['ridge_index'],layer['groove_index'])!=(1.,2.25,2.25):
            raise ValueError('Canonical scene did not preserve the real occupied index.')
        job=checked(client.post(endpoint+'/jobs',json=project)).json()['id']
        deadline=time.monotonic()+90
        while time.monotonic()<deadline:
            status=checked(client.get('/api/jobs/'+job)).json()
            if status['status']=='completed':break
            if status['status'] not in ('running','queued'):raise ValueError(str(status.get('error')))
            time.sleep(.2)
        else:raise TimeoutError('Canonical uniform-layer project did not finish.')
        bundle=state/'completed.zip';bundle.write_bytes(checked(client.get('/api/jobs/'+job+'/reproduce')).content)
    jobdir=state/'runs'/job
    if json.loads((jobdir/'project.json').read_bytes())!=project or json.loads((jobdir/'config.json').read_bytes())!=config:
        raise ValueError('Immutable project or compiled job differs from the submitted study.')
    control=native/'empty-ridge'/'arrays.npz';actual=jobdir/'arrays.npz'
    with np.load(control) as a,np.load(actual) as b:
        if set(a.files)!=set(b.files) or not all(a[k].tobytes()==b[k].tobytes() for k in a.files):
            raise ValueError('Independent true fields differ from the canonical project.')
        arrays=sorted(a.files)
    exports=replay(bundle,notebook.absolute(),worker.absolute())
    if not all(r['all_arrays_exact'] for r in exports['replays'].values()):raise ValueError('Portable optical results differ.')
    full=state/'replay-details.json';full.write_text(json.dumps(exports,indent=2)+'\n')
    result=dict(project_id=job,identical_imports=True,canonical_compiled_layer=layer,actual_arrays=arrays,
        canonical_project_sha256=sha(jobdir/'project.json'),compiled_sha256=sha(jobdir/'config.json'),
        independent_archive=sha(control),native_archive=sha(actual),export_bundle=sha(bundle),detailed_replay=sha(full),
        replays={k:{'all_arrays_exact':v['all_arrays_exact'],'max_error':max(v['max_absolute_by_array'].values())} for k,v in exports['replays'].items()},
        local_state=str(state.relative_to(Path.cwd())),expected_device='CPU',source_sha256=sha(Path(__file__)))
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(job,result['replays'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('state','native','worker','notebook','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();run(a.state,a.native,a.worker,a.notebook,a.output)
