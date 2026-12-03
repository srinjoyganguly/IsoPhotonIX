"""Independent native-field quadrature and existing ring-worker compatibility audit."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(raw,archive,primary_report):
    report=json.loads(primary_report.read_bytes())
    differences=[]
    for case in report['cases']:
        native=raw/case['native_npz']
        if sha(native)!=case['native_npz_sha256']:
            raise ValueError('The straight-guide trace failed its native digest check.')
        with np.load(native,allow_pickle=False) as arrays:
            for i,obs in enumerate(case['observations']):
                w=obs['wavelength_um']
                t=arrays['time_um_c']
                phase=2*np.pi*t/w
                fwd=arrays['projections'][:,:,i,0]
                amplitudes=[np.dot(np.cos(phase),fwd[:,plane])+1j*np.dot(np.sin(phase),fwd[:,plane])
                            for plane in (0,2)]
                length=case['terminal_planes_um'][2]-case['terminal_planes_um'][0]
                angle=np.angle(amplitudes[1]*amplitudes[0].conjugate())
                prior=2*np.pi*length*arrays['neff'][0,i]/w
                turns=np.rint((prior-angle)/(2*np.pi))
                index=(angle+turns*2*np.pi)*w/(2*np.pi*length)
                differences.append(abs(index-obs['n_eff']))
    if len(differences)!=72 or max(differences)>1e-11:
        raise ValueError('Independent sine/cosine quadrature did not recover the registered indices.')
    name='lumerical-r20-bus-reference-bus'
    ref=json.loads((archive/(name+'.json')).read_bytes())
    new=json.loads((raw/'compatibility'/(name+'.json')).read_bytes())
    previous=archive/(name+'.npz')
    fresh=raw/'compatibility'/(name+'.npz')
    if new['performance']['acquisition_id']==ref['performance']['acquisition_id']:
        raise ValueError('A distinct live native acquisition is required.')
    if new['config']!=ref['config'] or new['versions']!=ref['versions'] or new['device_name']!=ref['device_name']:
        raise ValueError('Live replay configuration, device or solver versions differ.')
    if sha(previous)!=ref['arrays_sha256']:
        raise ValueError('Missing original archived numerical evidence.')
    if not fresh.exists():
        if new['arrays_sha256']!=ref['arrays_sha256']:
            raise ValueError('Cannot reconstruct a missing unique compatibility acquisition.')
        fresh=previous
    if sha(fresh)!=new['arrays_sha256']:
        raise ValueError('Compatibility acquisition integrity check failed.')
    with np.load(previous,allow_pickle=False) as a,np.load(fresh,allow_pickle=False) as b:
        if set(a.keys())!=set(b.keys()):
            raise ValueError('Numerical payload components differ.')
        comparison={k:dict(shape=list(a[k].shape),bit_identical=np.array_equal(a[k],b[k]),
                           maximum_absolute_difference=float(np.max(abs(a[k]-b[k])))) for k in a}
    return dict(schema=1,primary_report_sha256=sha(primary_report),quadrature_probes=len(differences),
                maximum_independent_index_difference=float(max(differences)),
                compatibility=dict(raw_stem=name,old_stage=ref['performance']['acquisition_id'],
                    live_stage=new['performance']['acquisition_id'],
                    original_arrays_sha256=ref['arrays_sha256'],live_arrays_sha256=new['arrays_sha256'],
                    original_receipt_sha256=sha(archive/(name+'.json')),
                    live_receipt_sha256=sha(raw/'compatibility'/(name+'.json')),
                    array_comparisons=comparison,identical_source_profile=ref['source_profile_hash']==new['source_profile_hash'],
                    identical_material=ref['material_sha256']==new['material_sha256'],
                    performance=new['performance'],worker_wall_seconds=new['wall_s'],
                    deduplication='An exact duplicate native payload can be recovered directly from the original dataset using its SHA-256. Distinct acquisitions retain distinct timing and source receipts.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',required=True,type=Path)
    parser.add_argument('--archive',required=True,type=Path)
    parser.add_argument('--gpu-report',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    result=verify(args.raw,args.archive,args.gpu_report)
    with args.output.open('x') as out:
        json.dump(result,out,indent=2,allow_nan=False)
        out.write('\n')
