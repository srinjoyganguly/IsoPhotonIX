"""Verify native ring-stage provenance, elapsed timings and the 1550 nm modal projection.

Run with the archived raw directory. All published complex coefficients are checked
from the selected native basis bin using separate sine/cosine quadrature. A
reference used for multiple observables contributes only once to timing totals.
"""
import argparse
import hashlib
import json
from math import prod
from pathlib import Path

import numpy as np


WAVELENGTH_UM = 1.55
C_UM_PER_SECOND = 299792458e6
ABS_TOL = 2e-9
TIMES = ('compile_seconds', 'cuda_event_elapsed_seconds', 'synchronized_step_seconds', 'wall_seconds')
ROLES = (('bend', 'leg'), ('coupler', 'leg'), ('coupler', 'bus'),
         ('leg-reference', 'leg'), ('bus-reference', 'bus'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def center(wavelength):
    indices = np.flatnonzero(np.isclose(wavelength, WAVELENGTH_UM, rtol=0, atol=1e-13))
    if len(indices) != 1:
        raise ValueError('The source does not contain exactly one native 1550 nm sample.')
    return int(indices[0])


def quadrature(t, trace, wavelength=WAVELENGTH_UM):
    """Integrate each real native projected signal at the centre basis wavelength."""
    if len(t) < 3 or not np.isfinite(t).all() or t[0] <= 0:
        raise ValueError('Invalid trace sample times.')
    np.testing.assert_allclose(np.diff(t), t[0], rtol=1e-11, atol=1e-13)
    if trace.ndim != 3 or trace.shape[0] != len(t) or trace.shape[2] != 2:
        raise ValueError('Expected two directional projections per native modal plane.')
    if not np.isrealobj(trace) or not np.isfinite(trace).all():
        raise ValueError('Expected finite real native projections.')
    phase = 2 * np.pi * t / wavelength
    cols = trace.reshape(len(t), -1)
    terms = np.cos(phase) @ cols + 1j * (np.sin(phase) @ cols)
    return t[0] * terms.reshape(trace.shape[1:])


def read_stage(root, path):
    meta = json.loads(path.read_bytes())
    cfg, perf = meta['config'], meta['performance']
    role, launch = cfg['role'], cfg['launch']
    geom = cfg['geometry']
    vendor, mesh = geom['vendor'], geom['resolution']
    stem = f'{vendor}-r{mesh}-{role}-{launch}'
    if (role, launch) not in ROLES or path.stem != stem:
        raise ValueError(f'Stage identity disagrees with filename {path}.')
    group = path.parent.relative_to(root).as_posix()
    nominal_duration = {'lumerical': 160., 'tidy3d': 190.}[vendor]
    factor = {'.': 1, 'duration-x2': 2}[group]
    if cfg['duration_um_c'] != factor * nominal_duration:
        raise ValueError(f'Duration mismatch in {path}.')
    if (mesh not in (20, 24) or perf['grid_shape'] != geom['shape']
            or prod(geom['shape']) != perf['cells'] or perf['steps'] <= 0):
        raise ValueError(f'Unexpected grid or step count in {path}.')
    if (perf['platform'] != 'gpu' or not meta['device'].startswith('cuda:')
            or 'NVIDIA' not in meta['device_name'] or perf['device'] != meta['device']
            or perf['device_kind'] != meta['device_name']):
        raise ValueError(f'Missing consistent NVIDIA device confirmation in {path}.')
    timing = {key: perf[key] for key in TIMES if key != 'wall_seconds'}
    timing['wall_seconds'] = meta['wall_s']
    if not all(np.isfinite(v) and v > 0 for v in timing.values()):
        raise ValueError(f'Incomplete elapsed-time record in {path}.')
    array_path = path.with_suffix('.npz')
    arrays_sha = sha(array_path)
    if arrays_sha != meta['arrays_sha256']:
        raise ValueError(f'Native array checksum mismatch in {path}.')
    with np.load(array_path, allow_pickle=False) as raw:
        basis = center(raw['basis_wavelengths_um'])
        proj = raw['projections']
        t = raw['time_um_c']
        if proj.shape != (len(t), len(cfg['ports']), len(raw['basis_wavelengths_um']), 2):
            raise ValueError(f'Port count or basis shape mismatch in {path}.')
        np.testing.assert_allclose(t[-1], perf['steps'] * perf['dt_seconds'] * C_UM_PER_SECOND,
                                   rtol=1e-10)
        np.testing.assert_allclose(perf['simulated_time_fs'], perf['steps'] * perf['dt_seconds'] * 1e15, rtol=1e-10)
        np.testing.assert_allclose(perf['spacing_um'], 1/mesh, rtol=1e-12)
        fields = quadrature(t, proj[:, :, basis, :])
        neff = raw['neff'][:, basis].copy()
    summary = dict(path=path.relative_to(root).as_posix(), receipt_sha256=sha(path),
                   arrays_sha256=arrays_sha, acquisition_id=perf['acquisition_id'],
                   duration_multiplier=factor, requested_duration_um_c=cfg['duration_um_c'],
                   ports={port['name']:dict(axis=port['axis'], native_um=port['native_um'],
                         inward_sign=port['inward_sign']) for port in cfg['ports']},
                   device=meta['device'], hardware=meta['device_name'], versions=meta['versions'],
                   vendor=vendor, mesh=mesh, role=role, launch=launch, grid_shape=geom['shape'],
                   cells=perf['cells'], steps=perf['steps'], cell_steps=perf['cells']*perf['steps'],
                   dt_seconds=perf['dt_seconds'], simulated_time_fs=perf['simulated_time_fs'],
                   native_samples=len(t), step_batches=perf['step_batches'], **timing)
    return summary, cfg['ports'], fields, neff


def normalized(stage, reference):
    """Drive strength cancels. Positive-axis and negative-axis launches share the same logic."""
    row, ports, field, _ = stage
    refrow, refports, reffield, neff = reference
    launch = row['launch']
    ident = ('vendor', 'mesh', 'duration_multiplier', 'launch', 'native_samples', 'steps')
    if any(row[key] != refrow[key] for key in ident) or refrow['role'] != launch + '-reference':
        raise ValueError('Device and straight normalization traces do not match.')
    src = next(i for i, p in enumerate(ports) if p['name'] == launch + '_left')
    if ports[src] != refports[0]:
        raise ValueError('Straight reference and launch differ in plane, grid or gauge.')
    inward = 0 if refports[0]['inward_sign'] == 1 else 1
    inc = reffield[0, inward]
    if abs(inc) <= np.finfo(float).tiny:
        raise ValueError('No incident wave at the reference port.')
    s = {}
    for i, p in enumerate(ports):
        out = 0 if p['inward_sign'] == -1 else 1
        scatter = field[i, out] - (reffield[0, out] if i == src else 0)
        s[p['name']] = scatter / inc
    return s, dict(straight=reffield[1, inward]/inc, return_leakage=reffield[0, 1-inward]/inc,
                   incident_ratio=field[src, inward]/inc, n_eff=float(neff[0]))


def compare_coefficients(checked, expected):
    if checked.keys() != expected.keys():
        raise ValueError('Different port or observable names in centre checks.')
    error = max(abs(z - expected[name]) for name, z in checked.items())
    if error > ABS_TOL or not np.isfinite(error):
        raise ValueError(f'Centre complex coefficient disagrees by {error:g}; limit {ABS_TOL:g}.')
    return float(error)


def checked_column(stage, reference, values, expected):
    return dict(receipt_sha256=stage[0]['receipt_sha256'], reference_sha256=reference[0]['receipt_sha256'],
                native_values={name: [float(np.real(z)), float(np.imag(z))] for name, z in values.items()},
                max_complex_difference=compare_coefficients(values, expected))


def lumerical_port_indices(raw, stages, coupler, refs):
    """Verify bracketing native beta values before interpolation to the filed port wavelength."""
    port = refs['references']['lumerical']['loaded_ring_ports'][0]
    target, vendor_n = port['mode_wavelength_um'], port['neff']
    rows = []
    for run in coupler['runs']:
        if run['vendor'] != 'lumerical':
            continue
        wave = np.asarray(run['wavelength_um'])
        hi = int(np.searchsorted(wave, target))
        if not 0 < hi < len(wave):
            raise ValueError('The filed Ansys wavelength must be bracketed by native samples.')
        indices = [hi-1, hi]
        for launch, col in run['columns'].items():
            ref_sha = col['native_parts']['reference']['receipt_sha256']
            stage, ports, _, _ = stages[ref_sha]
            axis = ports[0]['axis']
            length = abs(ports[0]['native_um'][axis] - ports[1]['native_um'][axis])
            inc = 0 if ports[0]['inward_sign'] == 1 else 1
            valid = np.asarray(col['reference_beta_valid'])[indices]
            if not valid.all():
                raise ValueError('Unqualified bracketing native beta for Ansys comparison.')
            beta = []
            with np.load((raw/stage['path']).with_suffix('.npz'), allow_pickle=False) as data:
                basis = data['basis_wavelengths_um']
                signals = data['projections']
                for w in wave[indices]:
                    j = int(np.searchsorted(basis, w))
                    weight = (w-basis[j-1])/(basis[j]-basis[j-1])
                    # Use double precision for interpolation before independent quadrature.
                    trace = (1-weight)*signals[:,:,j-1,:].astype(float) + weight*signals[:,:,j,:].astype(float)
                    z = quadrature(data['time_um_c'], trace, w)
                    phase = np.angle(z[1,inc]/z[0,inc])
                    prior = 2*np.pi*np.interp(w,basis,data['neff'][0])*length/w
                    k = (phase+2*np.pi*round((prior-phase)/(2*np.pi)))/length
                    beta.append(k)
            published_beta = np.asarray(col['reference_beta_rad_um'])[indices]
            np.testing.assert_allclose(beta, published_beta, rtol=0, atol=ABS_TOL)
            native = float(np.interp(target, wave[indices], beta)*target/(2*np.pi))
            rows.append(dict(mesh=run['resolution'], launch=launch, straight_length_um=length, reference_sha256=ref_sha,
                             qualified_sample_wavelengths_um=wave[indices].tolist(), direct_beta_rad_per_um=beta,
                             native_longitudinal_n_eff=native, native_minus_Ansys=native-vendor_n,
                             difference_percent=100*(native-vendor_n)/vendor_n))
    if len(rows) != 4:
        raise ValueError('Require independent bus and leg controls at both Lumerical meshes.')
    return dict(Ansys_port=port, source_project_sha256=refs['files_fetched_and_verified']['project']['sha256'],
                method='Direct native time-domain Fourier sums at the two qualified wavelength samples; unwrap the '
                       'straight propagation phase using the native transverse mode only to resolve the integer cycle. '
                       'Interpolate beta linearly to the saved Ansys fundamental TE port wavelength and calculate '
                       'n_eff=beta*lambda/(2*pi). Native 2 um apertures, uniform spatial grid and fixed material '
                       'indices differ from the Ansys 3 um aperture, nonuniform grid and dispersive model.',
                rows=rows)


def verify(raw, bend, coupler, duration, refs):
    nominal = {f'{v}-r{m}-{role}-{source}.json' for v in ('lumerical', 'tidy3d')
               for m in (20, 24) for role, source in ROLES}
    paths = sorted([*raw.glob('*-r*-*.json'), *(raw/'duration-x2').glob('*-r*-*.json')])
    if {p.name for p in paths if p.parent == raw} != nominal:
        raise ValueError('Incomplete or unexpected nominal acquisition set.')
    stages = {}
    ids = set()
    for path in paths:
        stage = read_stage(raw, path)
        row = stage[0]
        if row['acquisition_id'] in ids:
            raise ValueError('GPU acquisition ID was counted twice.')
        ids.add(row['acquisition_id'])
        stages[row['receipt_sha256']] = stage
    used, checks = set(), []

    def pair(ref, dev):
        selected = [stages[p['receipt_sha256']] for p in (ref, dev)]
        for stage, part in zip(selected, (ref, dev), strict=True):
            arrays_sha = part['trace_sha256'] if 'trace_sha256' in part else part['arrays_sha256']
            if stage[0]['arrays_sha256'] != arrays_sha:
                raise ValueError('Published data and raw trace checksums disagree.')
            used.add(stage[0]['receipt_sha256'])
        return selected[1], selected[0]

    for source in (bend['cases'], bend['original_cases_followed_by_extension']):
        for label, case in source.items():
            stage, ref = pair(*case['native_receipts'])
            row = stage[0]
            if label != f"{row['vendor']}-r{row['mesh']}" or (row['role'], row['launch']) != ('bend', 'leg'):
                raise ValueError('Published bend case label or source disagrees with its native acquisition.')
            s, control = normalized(stage, ref)
            i = center(bend['wavelength_um'])
            measured = case['spectrum']
            expected = {k: complex(*measured[k][i]) for k in ('s11_physical', 's21_physical', 'straight',
                                                               'reference_return', 'incident_ratio')}
            values = dict(s11_physical=s['leg_left'], s21_physical=s['leg_right'], straight=control['straight'],
                          reference_return=control['return_leakage'], incident_ratio=control['incident_ratio'])
            axis = ref[1][0]['axis']
            plane = lambda port: port['native_um'][axis]
            distance = abs(plane(ref[1][0]) - plane(ref[1][1]))
            prior = 2*np.pi*control['n_eff']*distance/WAVELENGTH_UM
            angle = np.angle(control['straight'])
            beta = (angle + 2*np.pi*round((prior-angle)/(2*np.pi))) / distance
            for key, port in (('t_tangent', 'leg_right'), ('r_tangent', 'leg_left')):
                lead = plane(stage[1][0]) + plane(stage[1][1]) if key == 't_tangent' else 2*plane(stage[1][0])
                values[key] = s[port] * np.exp(-1j*beta*lead)
                expected[key] = complex(*measured[key][i])
            checks.append(checked_column(stage, ref, values, expected))
    def check_column(col, wave, vendor, mesh, launch, factor):
        part = col['native_parts']
        stage, ref = pair(part['reference'], part['device'])
        identity = ('role', 'vendor', 'mesh', 'launch', 'duration_multiplier')
        if tuple(stage[0][key] for key in identity) != ('coupler', vendor, mesh, launch, factor):
            raise ValueError('Published coupler column identifies a different native acquisition.')
        values, control = normalized(stage, ref)
        i = center(wave)
        expected = {k: complex(c['re'][i], c['im'][i]) for k, c in col['channels'].items()}
        for key, value in (('reference_forward_power', abs(control['straight'])**2),
                           ('reference_backward_power', abs(control['return_leakage'])**2),
                           ('incident_amplitude_ratio', abs(control['incident_ratio']))):
            values[key], expected[key] = value, col[key][i]
        checks.append(checked_column(stage, ref, values, expected))
    for run in coupler['runs']:
        for launch, col in run['columns'].items():
            check_column(col, run['wavelength_um'], run['vendor'], run['resolution'], launch, 1)
    for run in duration['runs']:
        check_column(run['full_duration_column'], duration['wavelength_um'], run['vendor'], run['resolution'],
                     run['launch'], 2)
    if used != set(stages):
        raise ValueError('One or more native acquisitions have no independently verified use in the analysis.')
    rows = [stage[0] for stage in stages.values()]
    def total(selected):
        return dict(acquisitions=len(selected), cell_steps=sum(r['cell_steps'] for r in selected),
                    **{key: sum(r[key] for r in selected) for key in TIMES})
    return dict(schema=1, wavelength_um=WAVELENGTH_UM, allowed_absolute_difference=ABS_TOL,
                complex_encoding='native_values are [real, imaginary]; powers and amplitude ratios have zero imaginary part.',
                method='Separate direct sine and cosine sums on the exact 1550 nm modal basis using native time samples. '
                       'Identical reference-plane normalization and coherent straight-return subtraction. Modal power is '
                       'independent of gauge. Complex checks retain the specified modal phases.',
                timing='Each unique native acquisition contributes once. CUDA events bracket synchronized batches and '
                       'include dispatch gaps. Synchronized stepping and per-acquisition wall time are separate clocks. '
                       'Exclusive kernel-active time was not acquired.',
                lumerical_straight_port_index=lumerical_port_indices(raw, stages, coupler, refs),
                totals=total(rows), by_duration={str(m):total([r for r in rows if r['duration_multiplier']==m])
                                                 for m in (1, 2)}, stages=rows, centre_checks=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('--verification', type=Path, default=Path('docs/verification'))
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    paths = [args.verification / name for name in ('isolated-ring-bend.json', 'curved-ring-coupler-spectrum.json',
                                                   'curved-ring-coupler-duration.json',
                                                   'isolated-ring-vendor-references.json')]
    result = verify(args.raw, *(json.loads(p.read_bytes()) for p in paths))
    result['published_input_sha256'] = {p.name:sha(p) for p in paths}
    with args.output.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
