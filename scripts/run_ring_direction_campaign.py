"""Run the seven explicit-CUDA direction acquisitions serially from one verified independent checkout."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import subprocess
import shutil
import time
import tempfile
from zipfile import ZipFile

from scripts.calibrate_layout_ports3d import gpu_lock_path
from scripts.freeze_loaded_ring_x_registration import freeze
from scripts.loaded_ring_direction import ORDER,PROTOCOL,ROOT,configuration
from scripts.loaded_ring_x_registration import digest


def verified_source(directory,expected=None):
    directory.mkdir(parents=True,exist_ok=True)
    archive=directory/'registered-numerics.zip';stage=directory/'frozen-source'
    if not archive.exists():
        if expected:raise FileNotFoundError('Expected the specified existing native source archive.')
        freeze(ROOT,directory,direction=True)
    if expected and digest(archive)!=expected:raise ValueError('Native source archive digest differs.')
    with ZipFile(archive) as bundle:
        if bundle.testzip() is not None:raise ValueError('CRC failure in frozen source.')
        manifest=json.loads(bundle.read('frozen-manifest.json'))
        if not expected:
            # Without an explicitly identified historical release, run only source that
            # is already present with the same bytes in this local project.
            for name,value in manifest['files'].items():
                check=ROOT/PurePosixPath(name)
                packed = (check.parent==ROOT/'docs/verification' and not os.path.lexists(check)
                          and check.name.endswith('-t3200-reciprocal-wall.json'))
                if (check.resolve()!=check or not check.is_relative_to(ROOT)
                        or not (check.is_file() or packed) or digest(check)!=value):
                    raise ValueError('Archived code differs from the checkout. Use the recorded acquisition SHA for a historical replay.')
        names=set(bundle.namelist())
        if names!=set(manifest['files'])|{'frozen-manifest.json'}:raise ValueError('Unexpected source archive members.')
        with tempfile.TemporaryDirectory(dir=directory,prefix='.verify-ring-sources-') as temp:
            proposed=Path(temp)/'source'
            restore=not stage.exists()
            if restore:proposed.mkdir()
            use=proposed if restore else stage
            verify_members(bundle,manifest,names,use,restore)
            if restore:proposed.rename(stage)
    return stage


def verify_members(bundle,manifest,names,stage,restore):
    for n in sorted(names):
        parts=PurePosixPath(n)
        if parts.is_absolute() or '..' in parts.parts or any(x in n for x in ('\\',':')):
            raise ValueError('Invalid archived source path.')
        contents=bundle.read(n)
        if n!='frozen-manifest.json' and hashlib.sha256(contents).hexdigest()!=manifest['files'][n]:
            raise ValueError('Frozen source manifest mismatch: '+n)
        path=stage/parts
        if restore:
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as stream:stream.write(contents)
        if path.is_symlink() or path.resolve()!=path or path.read_bytes()!=contents:
            raise ValueError('Extracted native source differs: '+n)
    if any(p.is_symlink() for p in stage.rglob('*')):raise ValueError('Unexpected link in the numerical source checkout.')
    if {p.relative_to(stage).as_posix() for p in stage.rglob('*') if p.is_file()}!=names:
        raise ValueError('Unexpected files in the native source checkout.')

def complete(data,case,stage,geometry):
    result=data/(case+'.json');resource=data/(case+'-resource.json')
    if not result.is_file() or not resource.is_file():return False
    m=json.loads(result.read_bytes());r=json.loads(resource.read_bytes())
    if m['config']!=configuration(case) or digest(data/(case+'.npz'))!=m['arrays_sha256'] or r['stage_sha256']!=digest(result):
        raise ValueError('Preserved case has inconsistent geometry or fields: '+case)
    if r['geometry_certificate_sha256']!=digest(geometry) or any(digest(stage/n)!=v for n,v in m['sources'].items()):
        raise ValueError('Preserved case belongs to another numerical implementation or geometry certificate.')
    return True


def device_sample():
    fields=('memory.used','memory.free','utilization.gpu','power.draw','temperature.gpu','clocks.sm')
    binary=shutil.which('nvidia-smi') or '/usr/lib/wsl/lib/nvidia-smi'
    # Under WSL a busy device can take more than three seconds to answer.
    # Preserve every timeout as an error, even on a successful propagation.
    out=subprocess.check_output([binary,'--query-gpu='+','.join(fields),'--format=csv,noheader,nounits'],
                                text=True,timeout=15,stderr=subprocess.DEVNULL)
    rows=out.strip().splitlines()
    if len(rows)!=1:raise ValueError('The campaign monitors exactly one physical GPU.')
    values=[]
    for v in rows[0].split(','):
        try:values.append(float(v.strip()))
        except ValueError:values.append(None)
    if len(values)!=len(fields):raise ValueError('Unexpected NVIDIA telemetry fields.')
    return values


def observed_run(cmd,stage,env,stream,record,native_receipt):
    start=time.monotonic();samples=[];errors=[]
    with subprocess.Popen(cmd,cwd=stage,env=env,stdout=stream,stderr=subprocess.STDOUT) as worker:
        try:
            while True:
                try:samples.append([time.monotonic()-start,*device_sample()])
                except (ValueError,OSError,subprocess.SubprocessError) as exc:errors.append(str(exc))
                try:code=worker.wait(timeout=5)
                except subprocess.TimeoutExpired:continue
                break
        except BaseException:
            if worker.poll() is None:worker.terminate()
            worker.wait()
            raise
    with record.open('x') as f:
        json.dump(dict(fields=['wall_seconds','memory_used_MiB','memory_free_MiB','GPU_utilization_percent','board_power_W','temperature_C','SM_clock_MHz'],
             samples=samples,returncode=code,stage_sha256=digest(native_receipt) if code==0 and native_receipt.is_file() else None,errors=errors,wall_s=time.monotonic()-start,
             scope='Approximately five-second whole-board NVIDIA samples include the desktop and other driver use. Maxima bound observed samples only; native CUDA event timing is recorded independently.'),f,separators=(',',':'),allow_nan=False)
    if code:raise subprocess.CalledProcessError(code,cmd)


def run(data,worker,geometry,expected):
    stage=verified_source(data,expected)
    if digest(stage/PROTOCOL)!=digest(ROOT/PROTOCOL):raise ValueError('The frozen native acquisition protocol differs from the current request.')
    env={**os.environ,'PYTHONPATH':str(stage),'PYTHONDONTWRITEBYTECODE':'1','JAX_PLATFORMS':'cuda',
         'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','XLA_PYTHON_CLIENT_PREALLOCATE':'false'}
    with gpu_lock_path().open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for case in ORDER:
            if complete(data,case,stage,geometry):continue
            attempt=1;log=data/(case+'.log')
            while log.exists():
                attempt+=1;log=data/(case+f'-attempt{attempt}.log')
            cmd=[str(worker),'scripts/loaded_ring_direction.py','acquire','--case',case,
                 '--directory',str(data),'--geometry',str(geometry)]
            with log.open('x') as stream:
                print('Starting',case,flush=True)
                observed_run(cmd,stage,env,stream,log.with_suffix('.telemetry.json'),data/(case+'.json'))
            if not complete(data,case,stage,geometry):raise ValueError('Missing native stage outputs: '+case)
            record=json.loads((data/(case+'.json')).read_bytes())
            print(case,record['performance']['cuda_event_elapsed_seconds'],record['performance']['steps'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,type=Path);p.add_argument('--worker',required=True,type=Path)
    p.add_argument('--geometry',required=True,type=Path);p.add_argument('--frozen-sha256')
    a=p.parse_args();run(a.data.resolve(),a.worker.absolute(),a.geometry.resolve(),a.frozen_sha256)
