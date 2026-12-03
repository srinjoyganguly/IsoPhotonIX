"""Verify a paired Studio export with direct signed native arrays and two independent cutoff runs."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def installed(python, site, *arguments, env=None):
    base={**os.environ,'PYTHONPATH':str(site),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1',
          'MKL_NUM_THREADS':'1','JAX_PLATFORMS':'cpu',**(env or {})}
    with tempfile.TemporaryDirectory(prefix='isophotonix-diffraction-pair-cli-') as work:
        run=subprocess.run([str(python),'-m','isophotonix',*map(str,arguments)],cwd=work,env=base,
                           capture_output=True,text=True,timeout=150)
    if run.returncode:
        raise ValueError((run.stdout+run.stderr)[-1500:])
    return run.stdout


def direct(report, fourier, finite):
    counts=Counter();errors=Counter();offsets=Counter()
    with np.load(fourier/'arrays.npz') as a, np.load(finite/'arrays.npz') as b:
        for sample in report['samples']:
            if sample['status']!='matched':
                continue
            w=sample['wavelength_um']
            i=int(np.flatnonzero(a['wavelength_um']==w)[0]);j=int(np.flatnonzero(b['wavelength_um']==w)[0])
            for row in sample['orders']:
                m=row['order']
                for side in ('r','t'):
                    value=row[side]
                    counts[value['status']]+=1
                    if value['status'] not in ('resolved','weak'):
                        assert value['phase_delta_rad'] is None and value['power_delta'] is None
                        continue
                    af=int(np.flatnonzero(a['orders']==m)[0]);bf=int(np.flatnonzero(b['orders']==m)[0])
                    x,y=a[side][i,af],b[side][j,bf]
                    dp=b['power_'+side][j,bf]-a['power_'+side][i,af]
                    errors['power']=max(errors['power'],abs(dp-value['power_delta']))
                    offsets['maximum_absolute_power_difference']=max(offsets['maximum_absolute_power_difference'],abs(dp))
                    errors['complex']=max(errors['complex'],abs(y-x-complex(value['amplitude_delta']['real'],value['amplitude_delta']['imag'])))
                    if value['status']=='resolved':
                        angle=math.atan2(y.imag*x.real-y.real*x.imag,y.real*x.real+y.imag*x.imag)
                        errors['phase']=max(errors['phase'],abs(angle-value['phase_delta_rad']))
                        errors['amplitude_ratio']=max(errors['amplitude_ratio'],abs(abs(y)/abs(x)-value['magnitude_ratio']))
                        offsets['maximum_absolute_eligible_phase_rad']=max(offsets['maximum_absolute_eligible_phase_rad'],abs(angle))
                    else:
                        assert value['phase_delta_rad'] is None and value['magnitude_ratio'] is None
    assert max(errors.values())<1e-12
    return {'original_order_side_counts':dict(counts),'direct_formula_maximum_errors':dict(errors),'differences':dict(offsets)}


def controls(context, first, second, directory):
    directory.mkdir(parents=True,exist_ok=True)
    outputs=[]
    for name,seed,ws in [('fourier',first,[1.5,1.55,1.65]),('fdfd',second,[1.45,1.5,1.55])]:
        cfg=load(seed/'config.json')
        cfg.update(period_um=1.5,incidence_deg=0.,top_index=1.,bottom_index=1.,
                   wavelength_um=ws,field_wavelength_index=ws.index(1.55),
                   layers=[dict(thickness_um=.25,ridge_index=1.,groove_index=1.,fill=1.,centre_fraction=0.)])
        origin=directory/(name+'-config.json');out=directory/name
        if not origin.exists():
            origin.write_text(json.dumps(cfg,indent=2)+'\n')
        assert load(origin)==cfg
        if not (out/'metadata.json').exists():
            installed(context.python,context.site,'run',origin,'--output',out,env={
                'ISOPHOTONIX_PERIODIC_CPU_PYTHON':str(context.python),'ISOPHOTONIX_FDFD_PYTHON':str(context.solver)})
        assert load(out/'metadata.json')['config']==cfg
        outputs.append(out)
    comparison=json.loads(installed(context.python,context.site,'diffraction','compare',*outputs))
    statuses={row['wavelength_um']:row['status'] for row in comparison['samples']}
    assert statuses=={1.45:'missing-wavelength',1.5:'masked',1.55:'matched',1.65:'missing-wavelength'}
    cutoff=next(s for s in comparison['samples'] if s['wavelength_um']==1.5)
    assert not cutoff['orders'] and cutoff['fourier']['status']==cutoff['fdfd']['status']=='masked'
    matched=next(s for s in comparison['samples'] if s['status']=='matched')
    center=next(r for r in matched['orders'] if r['order']==0)
    assert center['r']['status']=='weak' and center['r']['phase_delta_rad'] is None
    assert center['t']['status']=='resolved' and abs(center['t']['power_delta'])<1e-10
    assert abs(center['t']['phase_delta_rad'])<.02
    return {'config_sha256':{p.name:sha(p/'config.json') for p in outputs},
            'array_sha256':{p.name:sha(p/'arrays.npz') for p in outputs},'sample_state':statuses,
            'reasons_at_1p50_um':{k:cutoff[k]['reason'] for k in ('fourier','fdfd')},
            'zero_order_at_1p55_um':center,**direct(comparison,*outputs)}


def guard_checks(args):
    accepted=[]
    meta=load(args.fourier/'metadata.json')
    for field,wrong in [('field_component','Hy'),('normalization','unit incident power'),('reference_planes','rear phase moved by 1 um')]:
        with tempfile.TemporaryDirectory(prefix='isophotonix-pair-origin-check-') as temporary:
            folder=Path(temporary)
            os.link(args.fourier/'arrays.npz',folder/'arrays.npz')
            (folder/'metadata.json').write_text(json.dumps({**meta,field:wrong}))
            try:
                installed(args.python,args.site,'diffraction','compare',folder,args.fdfd)
            except ValueError as exc:
                if 'normalization and reference planes' not in str(exc):
                    raise
                accepted.append(field)
            else:
                raise AssertionError('Incorrectly accepted altered '+field)
    return accepted


def certify(args):
    browser=load(args.browser)
    report=json.loads(installed(args.python,args.site,'diffraction','compare',args.fourier,args.fdfd))
    assert report==browser
    for name,folder in [('fourier',args.fourier),('fdfd',args.fdfd)]:
        assert report[name]['array_sha256']==sha(folder/'arrays.npz')
    measured=direct(report,args.fourier,args.fdfd)
    control=controls(args,args.fourier,args.fdfd,args.controls)
    return {'schema':'isophotonix-periodic-pair-qualification','version':1,'protocol_sha256':sha(args.protocol),
            'procedure':'scripts/verify_diffraction_pair.py','installed_cli_equals_browser_json':True,
            'incompatible_conventions_rejected':guard_checks(args),'sources':{k:report[k] for k in ('fourier','fdfd')},'cell':report['cell'],'native_pair':measured,
            'independent_homogeneous_cutoff_control':control,
            'scope':'Two saved scalar TE solvers at matched planes. The differences quantify these saved settings. No vendor field phase is used.'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('python','solver','site','fourier','fdfd','browser','protocol','controls','receipt'):
        p.add_argument('--'+name,type=lambda k:Path(k).absolute(),required=True)
    args=p.parse_args()
    result=certify(args)
    args.receipt.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result['native_pair'],indent=2))
