"""Plan resolution-only project studies and compare measured modal matrices at their physical planes."""
from pathlib import Path
import hashlib
import json
import math

import numpy as np

from .archive_io import open_artifact
from .circuit_models import model_from_job
from .ports3d import ModalPortStudy
from .project import normalize_project, canonical_bytes
from .sparameters import ENTRIES, STAGES

MAX_CASES = 8
POWER_TOLERANCE = .02
PHASE_TOLERANCE_RAD = .10
PHASE_POWER_FLOOR = .01


def mesh_plan(project, study_id, resolutions):
    project = normalize_project(project)
    values = list(resolutions)
    if not 2 <= len(values) <= MAX_CASES or any(type(v) is not int for v in values):
        raise ValueError('Choose two to eight integer resolutions in cells per micrometre.')
    if values != sorted(set(values)):
        raise ValueError('Use distinct resolutions in increasing order.')
    base = project.compile(study_id)
    if not isinstance(base, ModalPortStudy):
        raise ValueError('Choose a finite-height straight or gap two-port study.')
    cases = []
    for resolution in values:
        data = project.model_dump()
        selected = next(s for s in data['studies'] if s['id'] == study_id)
        selected['settings']['resolution'] = resolution
        compiled = normalize_project(data).compile(study_id)
        estimate = compiled.estimate()
        cases.append({'resolution': resolution, 'config_sha256': _digest(compiled.model_dump()),
                      'project': data, 'estimate': estimate})
    return {'schema': 'isophotonix-modal-mesh-plan', 'schema_version': 1, 'study_id': study_id,
            'solver': base.solver, 'device': base.device, 'cases': cases,
            'maximum_total_cell_updates': sum(row['estimate']['maximum_cell_updates'] for row in cases)}


def _digest(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _read(path):
    with open_artifact(path) as source:
        return json.load(source)


def _coordinates(study, metadata):
    native = metadata['ports']
    layout = study.layout()
    centres = [layout['source_forward_x_um'], layout['source_reverse_x_um']]
    domain = [getattr(study.geometry.domain, axis) for axis in 'xyz']
    thickness = study.pml_um
    physical_gap = study.gap_um if study.device_kind == 'gap' else 0.
    if study.solver == 'fdtdx':
        grid = metadata['geometry_translation']
        dx = grid['grid_spacing_um']
        if not math.isclose(dx, 1 / study.resolution, rel_tol=0, abs_tol=1e-12) or not grid.get('material_grid_verified'):
            raise ValueError('FDTDX result did not verify the requested grid.')
        domain = grid['actual_domain_um']
        half = grid['grid_shape'][0] * dx / 2
        centres = [round((x + half) / dx) * dx - half for x in centres]
        thickness = grid['pml_cells'] * dx
        physical_gap = grid['actual_gap_um']
    else:
        centres = metadata['source']['source_x_um']
    positions = {'source_planes_um': centres, 'port_planes_um': [native['port_1_x_um'], native['port_2_x_um']],
                 'aperture_yz_um': native['aperture_yz_um'], 'domain_um': domain, 'pml_um': thickness}
    if not all(np.isfinite(np.asarray(v, dtype=float)).all() for v in positions.values()):
        raise ValueError('Invalid physical position in a native record.')
    return positions, physical_gap


def _run(directory):
    root = Path(directory)
    model = model_from_job(root)
    m = _read(root / 'metadata.json')
    job = _read(root / 'job.json')
    study = ModalPortStudy.model_validate(job['config'])
    platform = m['actual_device'].lower().split(':')[0]
    expected = 'cuda' if study.device == 'gpu' else 'cpu'
    if m['solver'] != study.solver or m['requested_device'] != study.device or platform != expected:
        raise ValueError('The worker and selected solver or device differ.')
    physics = study.model_dump(exclude={'resolution'})
    # A label can change without changing the physical device.
    physics['geometry'].pop('name', None)
    coordinates, gap = _coordinates(study, m)
    source = dict(m['source'])
    if study.solver == 'meep' and source.pop('eig_resolution', None) != study.resolution:
        raise ValueError('The Meep mode mesh must follow the electromagnetic grid.')
    source.pop('source_x_um', None)  # Compared as physical planes.
    native = model['source']
    method = {'source': source, 'implementation_sha256': native['implementation_sha256'],
              'versions': m['versions'], 'basis': model['basis_id'], 'device_name': m['device_name'],
              'mode_gauge': m['ports']['mode_gauge'], 'normalization': m['ports']['normalization']}
    stages = m['settlement']
    timing = {}
    for stage in STAGES:
        item = stages[stage]
        row = {'steps': item['time_steps'], 'wall_s': item['total_seconds'], 'settled': item['settled']}
        if study.device == 'gpu':
            if item.get('actual_device') != m['actual_device']:
                raise ValueError('Inconsistent target between CUDA stages.')
            row['performance'] = item['performance']
        timing[stage] = row
    valid = list(model['valid_bin'])
    if not all(row['settled'] for row in timing.values()):
        valid = [False] * len(valid)
    mask = np.asarray(valid, dtype=bool)
    s = np.full((len(valid), 2, 2), np.nan + 1j*np.nan)
    for i in np.flatnonzero(mask):
        s[i] = np.array(model['s_real'][i]) + 1j*np.array(model['s_imag'][i])
    info = {'job_id': job['id'], 'resolution': study.resolution, 'actual_device': m['actual_device'],
            'physical_coordinates': coordinates, 'represented_gap_um': gap, 'valid_bins': valid,
            'grid': study.estimate()['grid'], 'native_wall_s': m['total_seconds'], 'stages': timing,
            'job_elapsed_s': job.get('elapsed_s'), 'provenance': native}
    return {'info': info, 'physics': physics, 'method': method, 'wavelength': model['wavelength_um'], 's': s, 'valid': mask}


def _compare_pair(coarse, fine):
    left, right = coarse['info'], fine['info']
    mismatch = [key for key, value in left['physical_coordinates'].items()
                if not np.allclose(value, right['physical_coordinates'][key], atol=1e-9, rtol=0)]
    joint = coarse['valid'] & fine['valid']
    if mismatch:
        joint = np.zeros_like(joint)
    entries = {}
    for name, i, j in ENTRIES:
        a, b = coarse['s'][:, i, j], fine['s'][:, i, j]
        p, q = np.abs(a)**2, np.abs(b)**2
        strong = joint & (p > PHASE_POWER_FLOOR) & (q > PHASE_POWER_FLOOR)
        delta_power = [float(q[k]-p[k]) if ok else None for k, ok in enumerate(joint)]
        delta_phase = [float(np.angle(b[k]*np.conj(a[k]))) if ok else None for k, ok in enumerate(strong)]
        entries[name] = {'power_fine_minus_coarse': delta_power, 'phase_fine_minus_coarse_rad': delta_phase,
                         'power_pass': [None if d is None else abs(d) <= POWER_TOLERANCE for d in delta_power],
                         'phase_pass': [None if d is None else abs(d) <= PHASE_TOLERANCE_RAD for d in delta_phase]}
    power = [v for e in entries.values() for v in e['power_pass']]
    phase = [v for e in entries.values() for v in e['phase_pass']]
    def counts(values):
        return {'pass': values.count(True), 'fail': values.count(False), 'unresolved': values.count(None)}
    outcome = 'fail' if False in power + phase else 'inconclusive' if None in power + phase else 'pass'
    return {'resolutions': [left['resolution'], right['resolution']], 'matched_planes': not mismatch,
            'differing_physical_controls': mismatch, 'jointly_valid_bins': joint.tolist(),
            'power': counts(power), 'phase': counts(phase), 'outcome': outcome, 'entries': entries}


def compare_modal_meshes(directories):
    """Compare adjacent increasing resolutions. No interpolation, fitted phase or de-embedding."""
    paths = list(directories)
    if not 2 <= len(paths) <= MAX_CASES:
        raise ValueError('Choose two to eight completed native runs.')
    runs = [_run(path) for path in paths]
    runs.sort(key=lambda run: run['info']['resolution'])
    if len({r['info']['resolution'] for r in runs}) != len(runs):
        raise ValueError('Mesh comparisons require distinct resolutions.')
    first = runs[0]
    for run in runs[1:]:
        if run['physics'] != first['physics']:
            raise ValueError('Only spatial resolution may differ between the physical study configurations.')
        if run['method'] != first['method']:
            raise ValueError('Solver implementation, hardware, source, material or modal conventions differ.')
        if run['wavelength'] != first['wavelength']:
            raise ValueError('The runs must share the identical native wavelength grid.')
    return {'schema': 'isophotonix-modal-mesh-comparison', 'schema_version': 1,
            'wavelength_um': first['wavelength'], 'physics_sha256': _digest(first['physics']),
            'method': first['method'], 'thresholds': {'absolute_power': POWER_TOLERANCE,
            'absolute_phase_rad': PHASE_TOLERANCE_RAD, 'minimum_power_for_phase': PHASE_POWER_FLOOR},
            'runs': [r['info'] for r in runs], 'pairs': [_compare_pair(a, b) for a, b in zip(runs, runs[1:])]}

