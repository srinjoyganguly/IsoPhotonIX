"""Run the preregistered GPU grating coupon series, resume from authenticated native fields."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from scripts.grating_xz_analysis import load_stage,observe,stage_refs,summarize
from scripts.grating_xz_geometry import CASES
from scripts.grating_xz_gpu import file_sha

ORDER=('ridge-z1s0','film-z1s0','native','coarse-x','ridge-z2s0','film-z2s0','coarse-z','coarse-xz',
       'shift-x','ridge-z2s1','film-z2s1','shift-z','ridge-wide','native-wide')


def acquire(data,worker,case,scale):
    stem=f'{case}-t{scale}'
    if (data/(stem+'.json')).exists():
        saved=load_stage(data,case,scale)
        if any(file_sha(path)!=value for path,value in saved['meta']['sources'].items()):
            raise ValueError(f'Current numerical source differs from {stem}; retain the checkpoint separately.')
        return
    log=data/(stem+'.log')
    if log.exists():
        # Keep failed diagnostics, give a retry its own file.
        i=2
        while (data/f'{stem}-attempt{i}.log').exists():i+=1
        log=data/f'{stem}-attempt{i}.log'
    env={**os.environ,'PYTHONPATH':'.','PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1',
         'OMP_NUM_THREADS':'1','XLA_PYTHON_CLIENT_PREALLOCATE':'false'}
    with log.open('x') as stream:
        run=subprocess.run([str(worker),'scripts/grating_xz_gpu.py','--case',case,'--scale',str(scale),'--output',str(data)],
                           env=env,stdout=stream,stderr=subprocess.STDOUT)
    if run.returncode:
        raise RuntimeError(f'{stem} failed, see {log}')
    s=load_stage(data,case,scale);p=s['meta']['performance']
    print(json.dumps({'case':case,'time_scale':scale,'cuda_s':p['cuda_event_elapsed_seconds'],
          'cells':p['cells'],'steps':p['steps'],'residual':s['meta']['residual_field_norm']}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--worker',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--spectra',type=Path,required=True);p.add_argument('--analyze-only',action='store_true')
    a=p.parse_args();a.data.mkdir(parents=True,exist_ok=True)
    if not a.analyze_only:
        if set(CASES)!=set(ORDER):raise ValueError('The acquisition sequence omits a registered case.')
        for case in ORDER:
            acquire(a.data,a.worker,case,1)
            if case=='native':
                first=observe(*[load_stage(a.data,c,1) for c in ('native','ridge-z1s0','film-z1s0')])
                print(json.dumps({'first_native_1550nm':{k:float(first['windows'][k][-1,2])
                      for k in ('T','R','up','down','imbalance')},
                      'failed_center_checks':[k for k,v in first['checks'].items() if not v[2]]}),flush=True)
        nominal={k:load_stage(a.data,k,1) for k in ORDER};repeat=set()
        for case in ORDER:
            r,f=stage_refs(case)
            checks=observe(nominal[case],nominal[r],nominal[f])['checks']
            if not all(checks[k].all() for k in ('time_complex','time_flux','late_norm')):
                repeat.update((case,r))
        # A patterned coupon also loses its incident reference when the matching
        # ridge fails its own time checks. Repeat both at the same physical times.
        failed_ridges={r for r in ORDER if r.startswith('ridge') and
                      not all(observe(nominal[r],nominal[r],nominal[r])['checks'][k].all()
                              for k in ('time_complex','time_flux','late_norm'))}
        repeat.update(c for c in ORDER if stage_refs(c)[0] in failed_ridges)
        print(json.dumps({'registered_double_duration':sorted(repeat)}),flush=True)
        for case in ORDER:
            if case in repeat:acquire(a.data,a.worker,case,2)
    receipt=summarize(a.data,a.output,a.spectra)
    print('Completed',len(receipt['native_acquisitions']),'real NVIDIA acquisitions',flush=True)


if __name__=='__main__':main()
