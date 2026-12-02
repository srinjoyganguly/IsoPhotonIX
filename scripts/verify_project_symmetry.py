"""Measure finite-strip parity and FDTDX CPU/CUDA repeatability on both meshes.

Run from the checkout: PYTHONPATH=src:. .venv/bin/python scripts/verify_project_symmetry.py
--data-dir . --output /path/to/new-receipt.json. All native solves are real and serial.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

from backend.library_layout import build_design
from backend.project import normalize_project

MIRROR_LIMIT = .01
DEVICE_L2_LIMIT = 5e-5
ROUTES = (('meep', 'cpu'), ('fdtdx', 'cpu'), ('fdtdx', 'gpu'))


def study(solver, device, resolution, sampling='cell-center', homogeneous=False, displacement=0.):
    geometry = build_design('strip', {'length_um': 3., 'width_um': .5, 'height_um': .5},
                            placement={'x': displacement, 'y': 0, 'z': 0, 'rotation_deg': 0})['geometry']
    geometry = json.loads(json.dumps(geometry).replace(geometry['components'][0]['id'], 'symmetric-strip'))
    geometry['domain'] = {'x': 6., 'y': 3., 'z': 3.}
    if homogeneous:
        geometry['materials'][0]['n'] = geometry['objects'][0]['refractive_index'] = 1.
    return {'schema_version': 6, 'study_type': 'layout-3d', 'geometry': geometry,
            'solver': solver, 'device': device, 'resolution': resolution, 'duration_fs': 24.,
            'wavelength_um': 1.55, 'pml_um': .75, 'cladding_index': 1.,
            'source_um': dict.fromkeys('xyz', 0.), 'interface_sampling': sampling}


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(directory):
    meta = json.loads((directory / 'metadata.json').read_text())
    config = meta['config']
    grid = meta['geometry_translation']
    resolution = config['resolution']
    expected_core_cells = int(3 * .5**2 * resolution**3)
    if grid['objects'][0]['sampled_cells_before_overlaps'] != expected_core_cells or grid['source_um']['x'] != 0:
        raise ValueError('Expected strip volume or source mirror plane differs.')
    actual_device = meta['actual_device'].lower()
    if (config['device'] == 'gpu' and not actual_device.startswith('cuda:')) or (
            config['device'] == 'cpu' and not actual_device.startswith('cpu')):
        raise ValueError('The verified execution target differs from the requested device.')
    with np.load(directory / 'arrays.npz', allow_pickle=False) as arrays:
        x, y, z = (arrays[f'{axis}_um'] for axis in 'xyz')
        negative = (x > -1.125) & (x < -.375)
        positive = (x > .375) & (x < 1.125)
        np.testing.assert_allclose(x[positive], -x[negative][::-1], atol=1e-10, rtol=0)
        ey = arrays['field'].astype(np.float64)
        if not np.isfinite(arrays['fields']).all() or not ey.any():
            raise ValueError('A nonzero finite field is required.')
        cut = ey[np.abs(z) < .5, :, :][:, np.abs(y) < .5, :]**2
        left = float(cut[:, :, negative].sum())
        right = float(cut[:, :, positive].sum())
        if left + right <= 0:
            raise ValueError('The two apertures contain no field.')
    contrast = (left - right) / (left + right)
    perf = meta.get('performance', {})
    elapsed, native_rss = (directory.parent / (directory.name + '.time')).read_text().split()
    return {'solver': meta['solver'], 'device': meta['actual_device'], 'device_name': meta['device_name'],
            'versions': meta['versions'], 'cells': grid['cells'], 'shape_xyz': meta['grid_shape'],
            'core_cells': expected_core_cells, 'time_steps': meta['time_steps'],
            'final_time_fs': meta.get('simulated_time_fs', meta.get('actual_duration_fs')),
            'left_sum_Ey2': left, 'right_sum_Ey2': right, 'signed_mirror_contrast': contrast,
            'mirror_passed': abs(contrast) <= MIRROR_LIMIT,
            'material_grid_check': meta['material_grid_check'],
            'config_sha256': fingerprint(directory / 'config.json'),
            'arrays_sha256': fingerprint(directory / 'arrays.npz'),
            'source_sha256': meta['implementation_snapshot']['sha256'],
            'wall_seconds': float(elapsed), 'peak_rss_kib': int(native_rss) if native_rss != '-' else None,
            'compile_seconds': perf.get('compile_seconds'), 'step_seconds': perf.get('synchronized_step_seconds'),
            'cuda_event_seconds': perf.get('cuda_event_elapsed_seconds'),
            'kernel_active_seconds': perf.get('kernel_active_seconds')}


def paired_fields(cpu, gpu):
    cpu_meta, gpu_meta = [json.loads((d / 'metadata.json').read_text()) for d in (cpu, gpu)]
    if cpu_meta['time_steps'] != gpu_meta['time_steps'] or cpu_meta['simulated_time_fs'] != gpu_meta['simulated_time_fs']:
        raise ValueError('FDTDX targets do not share a final time.')
    with np.load(cpu / 'arrays.npz') as a, np.load(gpu / 'arrays.npz') as b:
        if set(a.files) != set(b.files):
            raise ValueError('Mismatched native result content.')
        for key in a.files:
            if key not in ('fields', 'field', 'raw_fields'):
                np.testing.assert_array_equal(a[key], b[key])
        first, second = (data['raw_fields'].astype(np.float64) for data in (a, b))
        if first.shape != second.shape or not np.isfinite(second).all() or not np.isfinite(first).all():
            raise ValueError('Invalid pair of native field volumes.')
        l2 = float(np.linalg.norm(first - second) / np.linalg.norm(first))
    return {'raw_vector_relative_l2': l2, 'passed': l2 <= DEVICE_L2_LIMIT}


def simulate(config, destination, data_dir):
    project = normalize_project(config)
    file = destination.with_suffix('.project.json')
    file.write_text(project.model_dump_json())
    command = [sys.executable, '-m', 'isophotonix', 'run', str(file), '--output', str(destination),
               '--data-dir', str(data_dir.resolve())]
    start = time.perf_counter()
    time_file = destination.parent / (destination.name + '.time')
    # GNU time captures the peak RSS of the launched solver tree on Linux.
    if sys.platform.startswith('linux') and Path('/usr/bin/time').exists():
        command = ['/usr/bin/time', '--format=%e %M', '-o', str(time_file), *command]
    subprocess.run(command, check=True, env={**os.environ, 'XDG_CACHE_HOME': str(destination.parent / 'cache')})
    if not time_file.exists():
        time_file.write_text(f'{time.perf_counter() - start} -')
    return destination


def observations(root):
    cases, device_checks = {}, {}
    for resolution in (16, 24):
        for sampling in ('cell-center', 'yee-average'):
            outputs = {}
            for solver, device in ROUTES:
                key = f'{sampling}-{solver}-{device}-{resolution}'
                outputs[solver, device] = root[key]
                cases[key] = measure(root[key])
            device_checks[f'{sampling}-{resolution}'] = paired_fields(outputs['fdtdx', 'cpu'], outputs['fdtdx', 'gpu'])
    for solver, device in (ROUTES[0], ROUTES[-1]):
        key = f'air-{solver}-{device}-16'
        cases[key] = measure(root[key])
    translated = {}
    for solver, device in (ROUTES[0], ROUTES[-1]):
        pair = [measure(root[f'translated-{sign}-{solver}-{device}-16']) for sign in ('plus', 'minus')]
        first, second = (item['signed_mirror_contrast'] for item in pair)
        translated[f'{solver}-{device}'] = {'positive_x': pair[0], 'negative_x': pair[1],
            'sign_reversal_error': abs(first + second),
            'passed': min(abs(first), abs(second)) > MIRROR_LIMIT and first * second < 0 and abs(first + second) <= .005}
    return {'geometry_um': {'length': 3., 'width': .5, 'height': .5, 'domain_xyz': [6., 3., 3.]},
            'material': 'n=2 strip and n=1 cladding; homogeneous controls set both to 1.',
            'drive': '1550 nm Ey point current on x=0, four-period onset, 24 fs requested.',
            'pml_um': .75,
            'observable': 'Signed difference (left-right)/(left+right) of sums of final Ey squared in mirrored apertures: 0.375<|x|<1.125 and |y|,|z|<0.5 um. This diagnostic is not a power or energy measurement.',
            'mirror_absolute_limit': MIRROR_LIMIT, 'fdtdx_cpu_cuda_raw_vector_relative_l2_limit': DEVICE_L2_LIMIT,
            'cases': cases, 'paired_fdtdx_devices': device_checks,
            'translated_control': {'core_displacements_um': [.25, -.25], 'absolute_sign_reversal_limit': .005,
                                   'minimum_absolute_contrast': MIRROR_LIMIT, 'pairs': translated},
            'corrected_gate_passed': all(case['mirror_passed'] for name, case in cases.items() if not name.startswith('cell-center'))
                and all(item['passed'] for item in device_checks.values())
                and all(item['passed'] for item in translated.values()),
            'qualification': 'Two mesh resolutions, one finite strip, one source. No commercial, transmission, reflection or geometry-general accuracy claim.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True, type=Path, help='Registered local solver environments')
    parser.add_argument('--output', required=True, type=Path, help='New small JSON receipt')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new receipt path.')
    with tempfile.TemporaryDirectory(prefix='isophotonix-field-parity-') as directory:
        root, outputs = Path(directory), {}
        for resolution in (16, 24):
            for sampling in ('cell-center', 'yee-average'):
                for solver, device in ROUTES:
                    key = f'{sampling}-{solver}-{device}-{resolution}'
                    outputs[key] = simulate(study(solver, device, resolution, sampling), root / key, args.data_dir)
        for solver, device in (ROUTES[0], ROUTES[-1]):
            key = f'air-{solver}-{device}-16'
            outputs[key] = simulate(study(solver, device, 16, homogeneous=True), root / key, args.data_dir)
            for sign, displacement in (('plus', .25), ('minus', -.25)):
                key = f'translated-{sign}-{solver}-{device}-16'
                config = study(solver, device, 16, 'yee-average', displacement=displacement)
                outputs[key] = simulate(config, root / key, args.data_dir)
        result = observations(outputs)
        with args.output.open('x') as output:
            json.dump(result, output, indent=2, allow_nan=False)
            output.write('\n')
    if not result['corrected_gate_passed']:
        raise SystemExit('Symmetry or target repeatability exceeded the declared tolerance.')


if __name__ == '__main__':
    main()
