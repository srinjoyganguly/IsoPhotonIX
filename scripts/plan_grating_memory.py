"""Compile the photonic GPU timestep on abstract shapes to inspect memory without running it."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.calibrate_finite_grating import memory_admission, memory_profile_name, native_stage, settings
from scripts.grating_cuda_identity import available_mib, cache_salt


def measured_baseline(model, free_mib):
    """Require a matching native measurement and recheck its original live memory reserve."""
    directory=ROOT/'docs/verification'
    routes=json.loads((directory/'finite-fiber-research-routes.json').read_bytes())['routes']
    wanted=(model['geometry'],model.get('grating_domain','full'),model.get('grating_material_model','volume-average'),model['resolution'])
    for route in routes:
        if (route['geometry'],route['domain'],route['material'],route['resolution'])!=wanted:
            continue
        if not route['memory_profile'] or route['memory_profile']!=memory_profile_name(model):
            break
        proof=json.loads((directory/route['proof']).read_bytes())
        for case in proof['cases']:
            if (case['arrays_sha256']!=route['arrays_sha256'] or
                (case['geometry'],case['material'],case['mesh'])!=(wanted[0],wanted[2],wanted[3])):
                continue
            stages=case['stages']
            if (len(case['valid_bins'])==5 and all(case['valid_bins']) and set(stages)=={'reference','device'} and
                all(v['settled'] and v['cuda_event_elapsed_seconds']>0 and v['steps']>1 for v in stages.values())):
                return dict(arrays_sha256=case['arrays_sha256'],receipt=route['proof'],
                            admission=memory_admission(dict(model,grating_allocator='platform'),free_mib))
    raise ValueError('A finer one-step observation requires a measured matching grating and an admitted memory profile.')



if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--geometry',choices=['compact','tidy3d','lumerical'],required=True)
    p.add_argument('--resolution',type=int,choices=(12,13,14,15,16,18,20,22,24),required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--grating-spectrum',choices=('standard','dense'),default='standard')
    p.add_argument('--grating-material-model',choices=('volume-average','direct-yee','residual-depth-only'),default='volume-average')
    p.add_argument('--reference',action='store_true',help='Compile the incident simulation instead of the device.')
    p.add_argument('--grating-domain',choices=('full','mirror-y'),default='full')
    p.add_argument('--observe-one-step',action='store_true',help='measure runtime allocation on an already executed mesh')
    args=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        os.environ['PHOTONICS_GRATING_DEVICE_SALT']=cache_salt(Path(tmp)).hex()
        if args.grating_spectrum=='dense' and args.resolution!=12:
            p.error('The dense monitor grid requires a dedicated 12-cell memory admission record.')
        m=settings(args.geometry,12,args.grating_material_model,args.grating_spectrum,args.grating_domain)
        m['resolution']=args.resolution
        if args.observe_one_step and args.resolution == 14 and args.grating_domain == 'full':
            sampling = '-direct' if args.grating_material_model == 'direct-yee' else ''
            version = 'v013' if sampling else 'v012'
            receipt = ROOT/'docs/verification'/f'{version}-grating3d-{args.geometry}{sampling}-r14.json'
            if not receipt.exists() or not json.loads(receipt.read_text())['passed']:
                p.error('14-cell resource observation requires its prior qualified full-run receipt.')
        baseline=None
        if args.observe_one_step and args.resolution not in (12,14):
            baseline=measured_baseline(m,available_mib())
        report=native_stage(m,args.reference,memory_plan=not args.observe_one_step,observe_one_step=args.observe_one_step)
        if baseline:
            report['prior_completed_baseline']=baseline
        report.update(grating_domain=args.grating_domain,grating_spectrum=args.grating_spectrum,grating_material_model=args.grating_material_model,
                      stage='reference' if args.reference else 'device')
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report))
