"""Rebuild the registered finite-height gap mesh record from four saved native jobs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.modal_mesh import compare_modal_meshes


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    ids = json.loads((args.campaign/'submitted.json').read_bytes())
    paths = [args.campaign/'runs'/ids[f'gap-r{resolution}'] for resolution in (14, 16, 18, 20)]
    report = compare_modal_meshes(paths)
    samples = json.loads((args.campaign/'resources.json').read_bytes())
    baseline = {}
    for name in ('arrays.npz', 'sparameters.npz'):
        with np.load(args.baseline/name, allow_pickle=False) as a, np.load(paths[1]/name, allow_pickle=False) as b:
            if set(a.files) != set(b.files):
                raise ValueError('Baseline array names differ.')
            matching = [key for key in a.files if a[key].dtype == b[key].dtype and a[key].shape == b[key].shape
                        and a[key].tobytes() == b[key].tobytes()]
            baseline[name] = {'primary_sha256': digest(paths[1]/name), 'baseline_sha256': digest(args.baseline/name),
                              'arrays': len(a.files), 'bit_identical_arrays': len(matching)}
    for row in report['runs']:
        row['primary_process_observation'] = samples[row['job_id']]
        row['port_index_from_lower_x_boundary'] = [
            (x + row['physical_coordinates']['domain_um'][0]/2)*row['resolution']
            for x in row['physical_coordinates']['port_planes_um']]
    # A separately written direct ratio on the raw two-port archives compares all native bins here.
    independent = []
    for j, pair in enumerate(report['pairs']):
        with np.load(paths[j]/'sparameters.npz') as a, np.load(paths[j+1]/'sparameters.npz') as b:
            worst_p = worst_a = 0.
            for name, i, k in [('S11',0,0),('S12',0,1),('S21',1,0),('S22',1,1)]:
                x,y = a['s'][:,i,k],b['s'][:,i,k]
                mask = a['valid_bin'] & b['valid_bin'] & a['mode_valid'] & b['mode_valid']
                assert mask.all() and (np.abs(x)**2 > .01).all() and (np.abs(y)**2 > .01).all()
                entry=pair['entries'][name]
                dp = y.real*y.real + y.imag*y.imag - (x.real*x.real + x.imag*x.imag)
                da = np.angle(y/x)
                worst_p=max(worst_p,float(max(abs(dp-entry['power_fine_minus_coarse']))))
                worst_a=max(worst_a,float(max(abs(da-entry['phase_fine_minus_coarse_rad']))))
            independent.append({'resolutions':pair['resolutions'],'max_abs_power_difference_between_methods':worst_p,
                                'max_abs_phase_rad_difference_between_methods':worst_a})
    report['qualification'] = {'protocol':'project-gap-mesh-protocol.json','protocol_commit':'e5cc8be',
        'baseline_id':args.baseline.name,'baseline_r16':baseline,'independent_formula':independent,
        'resource_method':'Primary native worker sampled using Linux /proc/PID/status VmRSS and VmHWM. KiB is 1024 bytes. Includes sampled solver process only. Sampling can miss short peaks. CPU acquisition.'}
    with args.output.open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()

