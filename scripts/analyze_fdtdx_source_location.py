"""Check the preregistered two-mesh, two-source finite-guide location control from immutable native fields."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from analyze_fdtdx_lorentz import fdtdx_checks, find, late
from analyze_periodic_fdfd import compact_save
from qualify_fdtdx_lorentz import PROTOCOL, load, sha

REGISTRATION = PROTOCOL.with_name('fdtdx-lorentz-source-location-protocol.json')
DIGEST = 'b1b2ccda9002e0ba495e90830a23f57a9062275ae4bb924aff9aaf983e7af685'


def summarize_ratio(value):
    return {
        'real': value.real,
        'imag': value.imag,
        'magnitude': abs(value),
        'phase_rad': float(np.angle(value)),
    }


def grid_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def signed_change(current, reference, valid):
    if not valid:
        return {'qualified': False, 'relative_magnitude_change': None, 'signed_phase_change_rad': None}
    ratio = current / reference
    return {
        'qualified': True,
        'relative_magnitude_change': abs(ratio) - 1.,
        'signed_phase_change_rad': float(np.angle(ratio)),
    }


def run(state, out):
    if sha(REGISTRATION) != DIGEST:
        raise ValueError('The finite-guide source-location preregistration changed.')
    design = load(REGISTRATION)['design']
    rows, responses, gates = {}, {}, {}
    material_grid_digests = {}
    for mesh in (20, 28):
        for source in ('original', 'common'):
            applied = design['common_requested_and_applied_source_um'] if source == 'common' else design['original_applied_um'][str(mesh)]
            for solver in ('fdtdx', 'meep'):
                signals, valid = [], True
                for role in ('full', 'weak'):
                    case = f'{solver}-r{mesh}-{source}-{role}'
                    folder, meta = find(state, solver, 'cpu', mesh, 90, role, source)
                    if meta['device'] != 'cpu':
                        raise ValueError(f'{case} did not select CPU')
                    with np.load(folder/'arrays.npz', allow_pickle=False) as archive:
                        labels = archive['design_object_labels']
                        epsilon = archive['design_epsilon']
                        coordinates = list(meta['source']['position_um'][a] for a in 'xyz')
                        receiver = list(meta['field_probe']['position_um'][a] for a in 'xyz')
                        if not np.allclose(coordinates, applied, atol=1e-13, rtol=0) or receiver != design['unchanged_probe_um']:
                            raise ValueError(f'{case} physical source/probe coordinate mismatch')
                        sx, sy, sz = meta['geometry_translation']['source_grid_index']
                        if labels[sz, sy, sx] != 1:
                            raise ValueError(f'{case} source is outside the registered guide')
                        digest = (grid_digest(labels), grid_digest(epsilon))
                        previous = material_grid_digests.setdefault(mesh, digest)
                        if digest != previous:
                            raise ValueError(f'{case} changed the physical material grid')
                        fit = late(archive['probe_times_fs'], archive['probe_electric'][:,1], 1.55, 90)
                        signals.append(complex(*fit['phasor_re_im'][-1]))
                        valid = valid and fit['qualified']
                        row = {
                            'job': folder.name, 'arrays_sha256': sha(folder/'arrays.npz'),
                            'config_sha256': sha(folder/'config.json'), 'runtime_sha256': sha(folder/'implementation.zip'),
                            'applied_source_um': coordinates, 'physical_probe_um': receiver, 'source_label': 1,
                            'actual_device': meta['actual_device'], 'steps': meta['time_steps'], 'timing': meta['timings'],
                            'actual_duration_fs': meta['actual_duration_fs'], 'grid_xyz': meta['grid_shape'],
                            'occupied_label_counts': np.bincount(labels.ravel()).tolist(),
                            'label_grid_sha256': digest[0], 'epsilon_grid_sha256': digest[1], 'receiver_fit': fit,
                        }
                        if solver == 'fdtdx':
                            row['physical_checks'] = fdtdx_checks(archive, meta, mesh)['checks']
                            kick = meta['source']['current_check']
                            row['current_check'] = kick
                            gates[case+'-native'] = all(row['physical_checks'].values()) and (
                                abs(kick['actual_zero_field_delta_Ey']/kick['expected_zero_field_delta_Ey']-1) <= 2e-6)
                        rows[case] = row
                responses[(mesh, source, solver)] = (signals[0]/signals[1], valid)
                gates[f'{solver}-r{mesh}-{source}-settled'] = valid

    cross, spatial, illumination, interaction = {}, {}, {}, {}
    for mesh in (20, 28):
        for source in ('original', 'common'):
            a, a_valid = responses[mesh, source, 'fdtdx']
            b, b_valid = responses[mesh, source, 'meep']
            valid = a_valid and b_valid
            key = f'r{mesh}-{source}'
            phase = float(np.angle(a/b)) if valid else None
            magnitude = abs(abs(a)-abs(b)) if valid else None
            cross[key] = {'qualified': valid, 'absolute_magnitude_difference': magnitude, 'signed_phase_difference_rad': phase}
            gates[key+'-cross-magnitude'] = valid and magnitude <= .15
            gates[key+'-cross-phase'] = valid and abs(phase) <= .18
    for solver in ('fdtdx', 'meep'):
        q = {}
        for mesh in (20,28):
            common, vc = responses[mesh,'common',solver]
            nominal, vn = responses[mesh,'original',solver]
            q[mesh] = common/nominal, vc and vn
            illumination[f'{solver}-r{mesh}'] = signed_change(common, nominal, vc and vn)
        interaction[solver] = signed_change(q[28][0], q[20][0], q[20][1] and q[28][1])
        for source in ('original','common'):
            fine, vf = responses[28,source,solver]
            coarse, vc = responses[20,source,solver]
            key = f'{solver}-{source}'
            change = signed_change(fine, coarse, vf and vc)
            spatial[key] = change
            gates[key+'-mesh-magnitude'] = change['qualified'] and abs(change['relative_magnitude_change']) <= .15
            gates[key+'-mesh-phase'] = change['qualified'] and abs(change['signed_phase_change_rad']) <= .18
    result = {'schema': 'isophotonix-finite-lorentz-source-location', 'version': 1, 'preregistration_sha256': DIGEST,
              'gates': gates, 'open': [k for k,v in gates.items() if not v], 'acquisitions': rows,
              'full_over_weak': {f'{solver}-r{mesh}-{src}': {**summarize_ratio(z),'qualified':qualified}
                                 for (mesh, src, solver),(z,qualified) in responses.items()},
              'cross_method': cross, 'mesh_change_at_each_source': spatial, 'source_change_at_each_mesh': illumination,
              'source_by_mesh_interaction': interaction}
    compact_save(out, result)
    print('cross',cross,'spatial',spatial,'source_by_mesh',interaction,'open',result['open'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.state, args.output)
