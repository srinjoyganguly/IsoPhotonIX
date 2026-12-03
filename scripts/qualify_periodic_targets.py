"""Acquire portable periodic projects on an explicitly selected local target; compare native arrays."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tempfile
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
from replay_periodic_export import replay


def http(base, route, value=None):
    body=None if value is None else json.dumps(value,allow_nan=False).encode()
    req=Request(base+route,data=body,headers={'Content-Type':'application/json'})
    with urlopen(req,timeout=120) as response:
        return response.read()


def get(base,route,value=None):
    return json.loads(http(base,route,value))


def compare_device_arrays(cpu, gpu):
    if set(cpu) != set(gpu) or not (np.all(cpu['valid_bin']) and np.all(gpu['valid_bin'])):
        raise ValueError('Periodic benchmark arrays or qualified wavelengths differ.')
    delta = {}
    for key in cpu:
        first, second = np.asarray(cpu[key]), np.asarray(gpu[key])
        if (first.shape != second.shape or first.dtype != second.dtype or not first.size
                or first.dtype.kind not in 'biufc' or not (np.isfinite(first).all() and np.isfinite(second).all())):
            raise ValueError(f'Invalid periodic array shape, type or nonfinite data: {key}')
        if first.dtype.kind in 'biu' or key in ('x_um','depth_um','wavelength_um','epsilon'):
            if not np.array_equal(first,second):
                raise ValueError('Periodic coordinate, material or discrete arrays differ: '+key)
        delta[key] = float(np.max(np.abs(first.astype(complex)-second)))
    if max(delta.values()) > 1e-9:
        raise ValueError(f'CPU and GPU complex spectra or fields differ: {delta}')
    return delta


def receipt(base, store, case, device, notebook, interpreter):
    polarization = 'te' if case == 'slant' else case
    if case == 'slant':
        project = get(base, '/api/periodic/slanted/project', {'slices': 24})
    else:
        project = get(base, '/api/periodic/example?polarization='+polarization)
    project['studies'][0]['settings']['device']=device
    target=get(base,'/api/periodic/target?device='+device)
    if not target['available'] or target['device']!=device:
        raise RuntimeError(target)
    saved=store/(case+'-'+device+'.json')
    if saved.is_file():
        job=json.loads(saved.read_bytes())
        if job['project']!=project:
            raise ValueError('Previous case used a different physical project.')
    else:
        study_id=project['studies'][0]['id']
        result=get(base,'/api/projects/'+study_id+'/jobs',project)
        job={'id':result['id'],'project':project}
        with saved.open('x') as stream:
            json.dump(job,stream)
    job_id=job['id']
    until=time.monotonic()+450
    while time.monotonic()<until:
        status=get(base,'/api/jobs/'+job_id)
        if status['status']=='completed':
            break
        if status['status'] not in ('queued','running'):
            raise RuntimeError(status.get('error','')+' '+status.get('logs','')[-1200:])
        time.sleep(.5)
    else:
        raise TimeoutError('The qualified local periodic job has not yet completed.')
    passport=get(base,'/api/jobs/'+job_id+'/passport')
    payload=http(base,'/api/jobs/'+job_id+'/export')
    with ZipFile(io.BytesIO(payload)) as z:
        config=json.loads(z.read('config.json'))
        meta=json.loads(z.read('metadata.json'))
        data=z.read('arrays.npz')
        sha=hashlib.sha256(data).hexdigest()
        if config['device']!=device or config['study_type']!='periodic-'+polarization or sha!=passport['array_sha256']:
            raise ValueError('Study, placement or result checksum differs.')
    with np.load(io.BytesIO(data)) as a:
        arrays={key:a[key] for key in a.files}
    component, field = ('Hy', 'magnetic') if polarization=='tm' else ('Ey', 'electric')
    reported=passport['numerical']
    if reported['field_component']!=component or reported['field_shape']!=list(arrays[field].shape):
        raise ValueError('Passport and measured field component or dimensions differ.')
    if not np.all(arrays['valid_bin']):
        raise ValueError('A benchmark wavelength was unresolved.')
    result=dict(job=job_id,project_id=project['id'],study_type=config['study_type'],placement=meta['actual_device'],
                versions=meta['versions'],numerical=passport['numerical'],timings=meta['timings'],
                duration_including_worker_start_s=status['elapsed_s'],sha256=sha)
    if device=='gpu':
        if not (meta['timings']['cuda_event_elapsed_seconds']>0 and 'NVIDIA' in meta['actual_device']):
            raise ValueError('Missing GPU timing or hardware evidence.')
        baseline=store/(case+'-cpu.json')
        cpu_id=json.loads(baseline.read_bytes())['id']
        raw=http(base,'/api/jobs/'+cpu_id+'/export')
        with ZipFile(io.BytesIO(raw)) as z,np.load(io.BytesIO(z.read('arrays.npz'))) as cpu:
            other_config=json.loads(z.read('config.json'))
            if {**other_config,'device':'gpu'}!=config or set(cpu.files)!=set(arrays):
                raise ValueError('The GPU and CPU studies have different geometries, basis, wavelengths or output keys.')
            diff=compare_device_arrays(cpu,arrays)
        result['maximum_absolute_differences_from_cpu']=diff
        with tempfile.TemporaryDirectory(prefix='isophotonix-periodic-bundle-') as temporary:
            bundle=Path(temporary)/'bundle.zip'
            bundle.write_bytes(http(base,'/api/jobs/'+job_id+'/reproduce'))
            result['export_replays']=replay(bundle,notebook.absolute(),interpreter.absolute())
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,required=True)
    parser.add_argument('--store',type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','gpu'),required=True)
    parser.add_argument('--notebook-python',type=Path)
    parser.add_argument('--solver-python',type=Path)
    parser.add_argument('--receipt',type=Path,required=True)
    parser.add_argument('--cases',nargs='+',choices=('te','tm','slant'),default=['te','tm','slant'])
    a=parser.parse_args()
    if a.device=='gpu' and (not a.notebook_python or not a.solver_python):
        parser.error('GPU qualification requires both explicitly registered interpreters for code replay.')
    a.store.mkdir(parents=True,exist_ok=True)
    result={}
    for case in a.cases:
        measured = receipt(f'http://127.0.0.1:{a.port}',a.store,case,a.device,a.notebook_python,a.solver_python)
        result[case] = measured
        checkpoint = a.store/(case+'-'+a.device+'-receipt.json')
        temporary = checkpoint.with_suffix('.tmp')
        temporary.write_text(json.dumps(measured, indent=2, allow_nan=False)+'\n')
        temporary.replace(checkpoint)
        print(case,measured['placement'],measured['timings'],flush=True)
    with a.receipt.open('x') as stream:
        json.dump(result,stream,allow_nan=False,indent=2)
        stream.write('\n')
