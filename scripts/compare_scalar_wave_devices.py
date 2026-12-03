"""Compare matched native scalar optics acquisitions, including their source snapshots, masks and target timings."""
import argparse
from pathlib import Path
import numpy as np

from qualify_fabricated_circuit import load, save, sha
from qualify_scalar_wave import DIGEST, PROTOCOL


def compare(state, names, gpu_state=None):
    if sha(PROTOCOL)!=DIGEST:
        raise ValueError('The registered scalar protocol changed.')
    cases={}
    for name in names:
        stores=(state, gpu_state or state)
        cpu,gpu=[load(root/(f'{name}-{device}-interface.json')) for root,device in zip(stores,('cpu','gpu'),strict=True)]
        folders=[root/'runs'/row['job'] for root,row in zip(stores,(cpu,gpu),strict=True)]
        if cpu['source_sha256']!=gpu['source_sha256']:
            raise ValueError('CPU and GPU jobs must use one frozen implementation.')
        meta=[load(d/'metadata.json') for d in folders]
        cfg=[dict(m['config']) for m in meta]
        if [c.pop('device') for c in cfg]!=['cpu','gpu'] or cfg[0]!=cfg[1]:
            raise ValueError('Cross-target optical settings differ.')
        if meta[0]['actual_device']!='CPU / NumPy' or 'NVIDIA' not in meta[1]['actual_device'].upper():
            raise ValueError('Missing actual CPU and NVIDIA GPU execution.')
        with np.load(folders[0]/'arrays.npz') as a, np.load(folders[1]/'arrays.npz') as b:
            if set(a.files)!=set(b.files):raise ValueError('Native archive schemas differ.')
            fields=[d['field_complex'] for d in (a,b)]
            delta=np.abs(fields[0]-fields[1])
            maximum=float(np.max(delta)/np.max(np.abs(fields[0])))
            per_plane=[float(np.max(v)/np.max(np.abs(ref))) for v,ref in zip(delta,fields[0],strict=True)]
            exact={k:bool(np.array_equal(a[k],b[k])) for k in a.files if k!='field_complex'}
        flux=max(abs(v['axial_scalar_flux']/w['axial_scalar_flux']-1) for v,w in zip(meta[1]['planes'],meta[0]['planes'],strict=True))
        timings=meta[1]['timings']
        success=maximum<=1e-9 and max(per_plane)<=1e-9 and all(exact.values()) and flux<=1e-10 and timings['cuda_event_seconds'] is not None and timings['cuda_event_seconds']>0
        cases[name]={'passed':success,'cpu_job':cpu['job'],'gpu_job':gpu['job'],'same_numerical_sources_sha256':cpu['source_sha256'],
            'cpu_arrays_sha256':cpu['raw_sha256'],'gpu_arrays_sha256':gpu['raw_sha256'],'actual_gpu':meta[1]['actual_device'],
            'gpu_versions':meta[1]['versions'],'grid_xy':meta[1]['geometry_summary']['grid_xy'],
            'padded_grid_xy':meta[1]['geometry_summary']['padded_grid_xy'],'distances_um':cfg[0]['distances_um'],
            'maximum_complex_error_relative_to_peak':maximum,'per_plane_error_relative_to_plane_peak':per_plane,
            'maximum_relative_forward_flux_difference':flux,'bitwise_identical_axes_pupil_and_masks':exact,
            'gpu_stage_timings':timings,'cpu_native_wall_seconds':meta[0]['total_seconds'],'gpu_native_wall_seconds':meta[1]['total_seconds']}
    return {'schema':'isophotonix-scalar-wave-cpu-gpu', 'schema_version':1,'protocol_sha256':DIGEST,'cases':cases,
        'all_passed':bool(cases) and all(v['passed'] for v in cases.values())}


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--state',required=True,type=Path)
    ap.add_argument('--cases',nargs='+',required=True);ap.add_argument('--output','-o',type=Path,required=True)
    ap.add_argument('--gpu-state',type=Path,help='Use a separately leased store with the same frozen sources')
    a=ap.parse_args();save(a.output,compare(a.state,a.cases,a.gpu_state))
