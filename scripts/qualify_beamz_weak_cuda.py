"""Compare the native weak-insert CUDA result against same-grid CPU fields and Meep."""
import argparse
import json
from pathlib import Path

import numpy as np

from backend.beamz_planar_results import read_arrays
from scripts.analyze_beamz_planar import digest, matrix
from scripts.measure_beamz_wide import MESHES

ROOT = Path(__file__).resolve().parents[1]


def compare_mesh(directory, mesh, original_record):
    original = directory / f'weak-r{mesh}'
    candidate = directory / f'weak-gpu-r{mesh}'
    cfg = json.loads((original / 'config.json').read_bytes())
    host = json.loads((original / 'metadata.json').read_bytes())
    gpu = json.loads((candidate / 'metadata.json').read_bytes())
    trial = json.loads((candidate / 'config.json').read_bytes())
    if digest(original / 'arrays.npz') != original_record['native_arrays_sha256']:
        raise ValueError('Original measured CPU archive differs from the registered holdout.')
    if host['config'] != cfg or gpu['config'] != trial or trial != dict(cfg, device='gpu'):
        raise ValueError('Only the execution target may change in this matched pair.')
    a = read_arrays(original, cfg, host)
    b = read_arrays(candidate, trial, gpu)
    q = matrix(original, mesh)
    masks = ('wavelength_um', 'valid_bin', 'reflection_phase_valid', 'transmission_phase_valid')
    grids = ('device_x_um', 'device_y_um', 'reference_epsilon', 'device_epsilon', 'device_frame_times_fs')
    checks = {key + '_exact': bool(np.array_equal(a[key], b[key])) for key in masks + grids}
    checks['physical_planes_equal'] = host['amplitude_planes_x_um'] == gpu['amplitude_planes_x_um']
    checks['all_bins_qualified'] = bool(np.all(a['valid_bin']) and np.all(b['valid_bin']))
    checks['weak_phase_withheld'] = not bool(np.any(b['reflection_phase_valid']))
    errors = {}
    for key in ('transmission', 'reflection'):
        complex_error = abs(b[key] - a[key])
        power_error = abs(abs(b[key])**2 - abs(a[key])**2)
        checks[key + '_complex'] = bool(np.all(complex_error <= .002))
        checks[key + '_power'] = bool(np.all(power_error <= .002))
        errors[key] = {'complex_abs': complex_error.tolist(), 'power_abs': power_error.tolist()}
    r = abs(b['reflection'])
    meep = abs(q['r'])
    checks['meep_reflection_magnitude'] = bool(np.all(abs(r - meep) <= .003))
    checks['weak_detection_above_existing_noise'] = bool(np.all(r > original_record['BeamZ_five_times_noise_floor']))
    stages = {}
    for role in ('reference', 'device'):
        perf = gpu['timings'][role]['performance']
        if not (perf['platform'] == 'gpu' and perf['steps'] > 0 and perf['cuda_event_elapsed_seconds'] > 0):
            raise ValueError('Expected physically acquired CUDA timings for both stages.')
        stages[role] = {key: perf[key] for key in ('acquisition_id','device_kind','grid_shape','cells','steps',
                        'dt_seconds','simulated_time_fs','cuda_event_elapsed_seconds','synchronized_step_seconds',
                        'stage_through_steps_seconds','kernel_active_seconds')}
    return dict(mesh=mesh,wavelength_um=b['wavelength_um'].tolist(),checks=checks,versions=gpu['versions'],
                arrays_sha256=digest(candidate/'arrays.npz'),cpu_arrays_sha256=original_record['native_arrays_sha256'],
                configured_target=trial['device'],actual_device=gpu['actual_device'],
                reflection_amplitude_cuda=r.tolist(),reflection_amplitude_meep=meep.tolist(),errors=errors,stages=stages)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    protocol = ROOT/'docs/verification/beamz-wide-weak-gpu-protocol.json'
    control = ROOT/'docs/verification/beamz-wide-weak.json'
    records = {r['cells_per_um']:r for r in json.loads(control.read_bytes())['rows'] if r['design']=='weak'}
    rows = [compare_mesh(args.directory, mesh, records[mesh]) for mesh in MESHES]
    outcome = dict(protocol_sha256=digest(protocol),cpu_control_sha256=digest(control),cases=rows,
                   passed=all(all(row['checks'].values()) for row in rows))
    with args.output.open('x') as stream:
        json.dump(outcome,stream,indent=2,allow_nan=False)
        stream.write('\n')
