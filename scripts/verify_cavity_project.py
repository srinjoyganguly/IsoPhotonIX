"""Qualify a portable DBR project against the recorded passive campaign and exported code."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from verify_causal_layout import bind


def acquire(state,baseline,receipt):
    state.mkdir(parents=True,exist_ok=True)
    with bind(state) as c:
        r=c.get('/api/cavities/dbr/example');r.raise_for_status();project=r.json()
        marker=state/'cavity.json'
        if marker.exists():job=json.loads(marker.read_bytes())['job']
        else:
            response=c.post('/api/projects/cavity-1/jobs',json=project);response.raise_for_status()
            job=response.json()['id'];marker.write_text(json.dumps({'job':job}))
        for _ in range(300):
            status=c.get('/api/jobs/'+job).json()
            if status['status']=='completed':break
            if status['status'] not in ('queued','running'):raise RuntimeError(status['error'])
            time.sleep(.5)
        else:raise TimeoutError('DBR project acquisition did not end within its budget.')
        physics=c.get('/api/jobs/'+job+'/cavity-loss');physics.raise_for_status()
        passport=c.get('/api/jobs/'+job+'/passport');passport.raise_for_status()
        for route in ('export','reproduce'):c.get('/api/jobs/'+job+'/'+route).raise_for_status()
    out=state/'runs'/job
    with np.load(baseline) as raw,np.load(out/'arrays.npz') as actual:
        results={k:float(np.max(abs(raw[k]-actual[k]))) for k in raw.files}
    row=physics.json();meta=row['metadata'];snap=json.loads((out/'project.json').read_bytes())
    if snap!=project:raise ValueError('Immutable project differs from user-selected scene.')
    report=dict(schema='isophotonix-cavity-project-v1',job=job,measured=meta['loss_accounting'],
        reference_trace_comparison=results,independent_primary_trace_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest(),
        verified_reference_trace_parity=all(v<=1e-11 for v in results.values()),
        checksums={key:hashlib.sha256((out/key).read_bytes()).hexdigest() for key in
                    ('config.json','project.json','arrays.npz','metadata.json','implementation.zip')},
        actual_device=meta['actual_device'],native_seconds=meta['wall_seconds'],steps=meta['time_steps'])
    with receipt.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['acquire','replay']);p.add_argument('--state',type=Path,required=True)
    p.add_argument('--baseline',type=Path);p.add_argument('--receipt',type=Path,required=True);p.add_argument('--notebook-python',type=Path)
    a=p.parse_args()
    if a.action=='acquire':acquire(a.state.resolve(),a.baseline,a.receipt)
    else:
        from verify_causal_film import replay
        replay(a.state.resolve(),a.receipt,a.notebook_python,case='dbr')
