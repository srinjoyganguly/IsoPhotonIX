"""Run or resume one active NVIDIA worker and verify the exact historic observer source."""
import argparse
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED

from scripts.calibrate_layout_ports3d import gpu_lock_path
from scripts.restore_ring_numerics import rebuild
from scripts.ring_upper_response import ORDER,PROTOCOL,configuration
from scripts.loaded_ring_x_registration import ROOT,digest
from scripts.run_ring_direction_campaign import observed_run,verified_source

EXTRA=('scripts/ring_upper_response.py',str(PROTOCOL))
BASE_SHA='47478adcb660c9f4af4e962b2310a78410c0f4b9175e47b2a0b799b0c49053d4'


def frozen_archive(data,revision,expected):
    """Restore the known-good signed observer unchanged, then add the two declared inputs."""
    import re
    if not re.fullmatch('[0-9a-f]{40}',revision):raise ValueError('Supply the exact full source commit.')
    previous,raw=rebuild('circulation')
    if previous['expected_sha256']!=BASE_SHA:raise ValueError('The original signed native observer changed.')
    data.mkdir(parents=True,exist_ok=True);dest=data/'registered-numerics.zip'
    with ZipFile(io.BytesIO(raw)) as base:
        contents={n:base.read(n) for n in base.namelist() if n!='frozen-manifest.json'}
    for path in EXTRA:
        contents[path]=subprocess.check_output(['git','cat-file','blob',revision+':'+path],cwd=ROOT)
    manifest={'files':{n:hashlib.sha256(b).hexdigest() for n,b in contents.items()},
              'git_head':revision,'scope':'Exact source of the original curved interior observer plus the registered upper-bus intervention and physical protocol.'}
    contents['frozen-manifest.json']=(json.dumps(manifest,sort_keys=True,indent=2)+'\n').encode()
    buf=io.BytesIO()
    with ZipFile(buf,'w') as bundle:
        for name,b in sorted(contents.items()):
            info=ZipInfo(name);info.compress_type=ZIP_DEFLATED;bundle.writestr(info,b)
    out=buf.getvalue();identity=hashlib.sha256(out).hexdigest()
    if expected and expected!=identity:raise ValueError('Reconstructed native upper-half source hash differs.')
    if dest.exists():
        if dest.read_bytes()!=out:raise ValueError('Different source archive already exists in the output directory.')
    else:
        with tempfile.NamedTemporaryFile(dir=data,prefix='.source-') as f:
            f.write(out);f.flush();os.fsync(f.fileno())
            try:os.link(f.name,dest)
            except FileExistsError:
                if dest.read_bytes()!=out:raise ValueError('Conflicting concurrent source.')
    return identity


def complete(data,case,stage,certificate):
    mp=data/(case+'.json');npz=data/(case+'.npz');rp=data/(case+'-resource.json')
    if not all(p.is_file() for p in (mp,npz,rp)):return False
    m=json.loads(mp.read_bytes());r=json.loads(rp.read_bytes());g=json.loads(certificate.read_bytes())
    if m['config']!=configuration(case) or m['material_sha256']!=g['cases'][case]['material_sha256']:
        raise ValueError('Saved upper-ring configuration or tensor differs.')
    if digest(npz)!=m['arrays_sha256'] or r['stage_sha256']!=digest(mp) or r['geometry_certificate_sha256']!=digest(certificate):
        raise ValueError('Upper-ring field or identity check failed.')
    if any(digest(stage/name)!=v for name,v in m['sources'].items()):raise ValueError('The saved stage used a different numerical source.')
    perf=m['performance']
    if perf['platform']!='gpu' or 'NVIDIA' not in m['device_name'] or perf['steps']!=111966 or not perf['cuda_event_elapsed_seconds']>0:
        raise ValueError('Expected the registered full native CUDA run.')
    return True


def run(data,worker,certificate,revision,expected):
    identity=frozen_archive(data,revision,expected);stage=verified_source(data,identity)
    if digest(stage/PROTOCOL)!=digest(ROOT/PROTOCOL):raise ValueError('Current scientific protocol and frozen protocol differ.')
    print('Verified upper-ring source',identity,flush=True)
    env={**os.environ,'PYTHONPATH':str(stage),'PYTHONDONTWRITEBYTECODE':'1','JAX_PLATFORMS':'cuda',
         'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','XLA_PYTHON_CLIENT_PREALLOCATE':'false'}
    with gpu_lock_path().open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for case in ORDER:
            if complete(data,case,stage,certificate):continue
            partial=[p for p in (data/(case+'.npz'),data/(case+'.json'),data/(case+'-resource.json')) if p.exists()]
            if partial:
                # Never attribute a recovery process's memory measurements to an interrupted acquisition.
                hold=data/(case+'-incomplete-'+str(time.time_ns()));hold.mkdir()
                for p in partial:p.rename(hold/p.name)
            log=data/(case+'.log');n=1
            while log.exists():n+=1;log=data/(case+f'-attempt{n}.log')
            cmd=[str(worker),'scripts/ring_upper_response.py','acquire','--case',case,'--data',str(data),'--certificate',str(certificate)]
            with log.open('x') as stream:
                print('Starting',case,flush=True)
                observed_run(cmd,stage,env,stream,log.with_suffix('.telemetry.json'),data/(case+'.json'))
            if not complete(data,case,stage,certificate):raise ValueError('Missing physical stage results.')
            m=json.loads((data/(case+'.json')).read_bytes());print(case,m['performance']['cuda_event_elapsed_seconds'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('task',choices=('freeze','run'))
    p.add_argument('--data',required=True,type=Path);p.add_argument('--source-commit',required=True)
    p.add_argument('--expected-sha256');p.add_argument('--worker',type=Path);p.add_argument('--certificate',type=Path)
    a=p.parse_args();d=a.data.resolve()
    if a.task=='freeze':print(frozen_archive(d,a.source_commit,a.expected_sha256))
    else:run(d,a.worker.resolve(),a.certificate.resolve(),a.source_commit,a.expected_sha256)
