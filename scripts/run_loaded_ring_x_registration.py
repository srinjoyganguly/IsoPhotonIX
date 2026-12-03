"""Run the matched physical x-registration protocol in its declared priority order."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess

from scripts.loaded_ring_x_registration import PROTOCOL,digest,key,read


def invoke(command,log,env):
    count=1
    candidate=log
    while candidate.exists():
        count+=1;candidate=log.with_name(log.stem+f'-attempt{count}'+log.suffix)
    with candidate.open('x') as stream:
        p=subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT)
    if p.returncode:raise RuntimeError(f'Native run failed; retained {candidate}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('data','public','worker','output','spectra','memory-plan'):
        p.add_argument('--'+n,required=True,type=Path)
    p.add_argument('--extension-cutoff-utc',required=True,help='Absolute UTC end of optional run budget')
    a=p.parse_args();data=a.data;data.mkdir(parents=True,exist_ok=True)
    end=datetime.fromisoformat(a.extension_cutoff_utc)
    if end.tzinfo is None:raise ValueError('Explicit UTC offset required.')
    env={**os.environ,'PYTHONPATH':'.','PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1',
         'OMP_NUM_THREADS':'1','XLA_PYTHON_CLIENT_PREALLOCATE':'false'}
    if not a.memory_plan.exists():
        invoke([str(a.worker),'scripts/profile_ring_wall_memory.py','--source','.', '--vendor','lumerical',
            '--model','reciprocal-wall','--base-mesh','16','--candidate-mesh','24','--output',str(a.memory_plan)],
            data/'fresh-memory-plan.log',env)
    print('Fresh memory admission',digest(a.memory_plan),flush=True)
    def acquire(mesh,role,scale=1):
        n=key(mesh,role,scale)
        invoke([str(a.worker),'scripts/loaded_ring_x_registration.py','--mesh',str(mesh),'--role',role,
                '--scale',str(scale),'--data',str(data),'--memory-plan',str(a.memory_plan)],data/(n+'.log'),env)
        m,_=read(data,n)
        print(n,m['native']['performance']['cuda_event_elapsed_seconds'],m['native']['time_steps'],flush=True)
    for mesh in (20,24):
        for role in ('bottom-reference','top-reference','zero','plus-half'):
            acquire(mesh,role)
    for mesh in (20,24):acquire(mesh,'minus-half')
    base=[str(a.worker),'scripts/qualify_loaded_ring_x_registration.py','--data',str(data),'--public',str(a.public),
          '--output',str(a.output),'--spectra',str(a.spectra)]
    cpu={**env,'JAX_PLATFORMS':'cpu'}
    subprocess.run(base,env=cpu,check=True)
    report=json.loads(a.output.read_bytes())
    remaining=(end-datetime.now(timezone.utc)).total_seconds()
    todo=[(mesh,role) for mesh in (24,20) for role in ('zero','plus-half','minus-half')
          if report['cases'][key(mesh,role)]['primary_time_extension_trigger']]
    selected=todo[0] if todo and remaining>=70*60 else None
    decision={'prospective_seconds_to_cutoff':remaining,'triggered':todo,'selected':selected,
              'cutoff_utc':end.isoformat(),'protocol_sha256':digest(PROTOCOL)}
    decision_file=data/'duration-decision.json'
    if decision_file.exists():decision=json.loads(decision_file.read_bytes())
    else:decision_file.write_text(json.dumps(decision,indent=2)+'\n')
    if decision['selected']:
        mesh,role=decision['selected'];acquire(mesh,role,2)
    subprocess.run(base,env=cpu,check=True)


if __name__=='__main__':main()
