"""Serial, resumable acquisition of the registered complete-source differential bend fixtures."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from scripts.differential_bend import VENDORS,name
from scripts.differential_bend_analysis import fingerprint,read_stage
from scripts.differential_bend_source import SOURCE_PROTOCOL
from scripts.qualify_differential_bend import longer_required


def acquire(args,vendor,mesh,angle,fixture,placement,scale):
    stem=name(vendor,mesh,angle,fixture,placement,scale)+'-matched-loss'
    job=args.data/(stem+'.json')
    if job.is_file():
        rr,_=read_stage(args.data,vendor,mesh,angle,fixture,placement,scale)
        if rr['sources'][SOURCE_PROTOCOL]!=fingerprint(Path(SOURCE_PROTOCOL)) or rr['config'].get('source_switch_end_sigma')!=12:
            raise ValueError('Unexpected resume identity for '+str(job))
        return True
    command=[str(args.worker),'scripts/differential_bend_source.py','--vendor',vendor,'--mesh',str(mesh),
             '--angle',str(angle),'--fixture',fixture,'--placement',placement,'--duration-scale',str(scale),
             '--output',str(args.data)]
    attempts=sorted(args.data.glob(stem+'-attempt*.log'))
    for attempt in range(2):
        log=args.data/f'{stem}-attempt{len(attempts)+attempt+1}.log'
        env=dict(os.environ)
        if attempt:env['XLA_PYTHON_CLIENT_ALLOCATOR']='platform'
        with log.open('x') as stream:
            proc=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,env=env)
        if not proc.returncode:return True
        trace=log.read_text(errors='replace').lower()
        oom=any(s in trace for s in ('out of memory','resource_exhausted','cuda_error_out_of_memory','failed to allocate'))
        if not oom:break
    print('FAILED native case '+stem,flush=True)
    return False


def campaign(args):
    args.data.mkdir(exist_ok=True,parents=True)
    for vendor in VENDORS:
        for placement in ('nominal','moved'):
            for mesh in (20,24):
                ok=True
                for role in ('x','y','isolation','arc'):
                    for angle in (270,90):
                        ready=acquire(args,vendor,mesh,angle,role,placement,1)
                        ok=ok and ready
                if not ok:continue
                extension=longer_required(args.data,vendor,mesh,placement)
                print(json.dumps({'vendor':vendor,'mesh':mesh,'placement':placement,'extensions':extension}),flush=True)
                for angle,role in extension:
                    acquire(args,vendor,mesh,angle,role,placement,2)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',required=True,type=Path)
    parser.add_argument('--worker',required=True,type=Path,help='Python interpreter with registered NVIDIA FDTDX and JAX.')
    campaign(parser.parse_args())
