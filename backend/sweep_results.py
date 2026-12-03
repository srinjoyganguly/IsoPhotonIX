"""Read one native spectral channel for each physical case, preserving its wavelength grid."""
import json

from .archive_io import open_artifact
from .parameter_sweep import digest
from .sweep_replay import check_case_inputs, check_plan_identity


class UnknownSweep(LookupError):
    pass


def records(manager, request_id):
    with manager.lock:
        rows = [(j.copy(), j['queue']['sweep_request'].copy()) for j in manager.jobs.values()
                if j.get('queue', {}).get('sweep_request', {}).get('request_id') == str(request_id)]
    if not rows:
        raise UnknownSweep('Unknown parameter sweep.')
    rows.sort(key=lambda item: item[1]['index'])
    first = rows[0][1]
    indices = [spec['index'] for _, spec in rows]
    if (len(indices) != len(set(indices)) or min(indices) < 0 or max(indices) >= first['count']
            or any(r['plan_sha256'] != first['plan_sha256'] or r['count'] != first['count']
                   or r['axes'] != first['axes'] or r.get('sampling') != first.get('sampling') for _, r in rows)):
        raise ValueError('The persisted sweep has inconsistent case records.')
    if len(rows)==first['count']:
        check_plan_identity(first['plan_sha256'],rows[0][0]['project']['study_id'],first['axes'],
                            first.get('sampling',{'kind':'cartesian'}),[spec for _,spec in rows])
    return rows


def samples(directory, config, direction, order, parameter):
    kind = config['study_type']
    if kind in ('periodic-te', 'periodic-tm'):
        import numpy as np
        from .periodic_results import measured_arrays
        _, a = measured_arrays(directory, config)
        selected = np.flatnonzero(a['orders'] == order)
        if not len(selected):
            raise ValueError(f'Signed order {order} is outside the stored Fourier basis.')
        i = int(selected[0])
        rows = []
        for k, wl in enumerate(a['wavelength_um']):
            valid = bool(a['valid_bin'][k])
            coefficient = a[direction][k, i]
            power = float(a['power_'+direction][k, i]) if valid else None
            phase_valid = valid and power > .01
            rows.append({'wavelength_um': float(wl), 'valid': valid, 'power': power,
                         'real': float(coefficient.real) if valid else None,
                         'imag': float(coefficient.imag) if valid else None, 'phase_valid': phase_valid,
                         'phase_rad': float(np.angle(coefficient)) if phase_valid else None})
        return f'{direction.upper()} order {order}', rows
    if kind in ('waveguide-ports-3d', 'taper-ports-3d'):
        from .sparameters import stored_sparameters, sparameters_response
        with open_artifact(directory/'metadata.json') as f:
            metadata = json.load(f)
        if metadata['config'] != config:
            raise ValueError('Stored modal metadata differs from the queued physical configuration.')
        spec = sparameters_response(stored_sparameters(directory, metadata), metadata)
        channel = spec['parameters'][parameter]
        return parameter, [{'wavelength_um': wl, 'valid': spec['valid_bin'][i],
                            **{k: channel[k][i] for k in ('real', 'imag', 'power', 'phase_valid', 'phase_rad')}}
                           for i, wl in enumerate(spec['wavelength_um'])]
    return None, []


def result(manager, request_id, direction='t', order=0, parameter='S21'):
    rows = records(manager, request_id)
    first = rows[0][1]
    cases = []
    is_strip = rows[0][0]['config']['study_type']=='strip-vector-modes'
    for job, registered in rows:
        if digest(job['config']) != registered['config_sha256']:
            raise ValueError('The run configuration differs from the registered sweep.')
        directory = manager.directory/job['id']
        case = {k: registered[k] for k in ('index', 'coordinates', 'config_sha256', 'project_sha256')}
        case.update(job_id=job['id'], status=job['status'], error=job.get('error'), elapsed_s=job.get('elapsed_s'),
                    channel=None, samples=[])
        with open_artifact(directory/'project.json') as f:
            check_case_inputs(first['axes'],registered,json.load(f),job['config'],job['project'])
        if job['status'] == 'completed':
            if is_strip:
                from .strip_mode_results import read_fields
                from .strip_sweep import measurement
                with open_artifact(directory/'metadata.json') as f:metadata=json.load(f)
                read_fields(directory,job['config'],metadata)
                case['mode']=measurement(job['config'],metadata)
            else:
                case['channel'], case['samples'] = samples(directory, job['config'], direction, order, parameter)
        cases.append(case)
    report = {'request_id': str(request_id), 'plan_sha256': first['plan_sha256'], 'axes': first['axes'],
            'sampling': first.get('sampling', {'kind':'cartesian'}), 'count': first['count'], 'fully_submitted': len(cases) == first['count'],
            'complete': len(cases) == first['count'] and all(c['status'] == 'completed' for c in cases),
            'solver': rows[0][0]['config']['solver'], 'device': rows[0][0]['config']['device'], 'cases': cases}
    if is_strip:
        from .strip_sweep import mesh_report
        report['study_type']='strip-vector-modes'
        criteria=report['sampling'].get('strip_mesh_limits')
        registered_cases=cases
        if criteria:
            available={row['index']:row for row in cases}
            registered_cases=[available.get(i,{'index':i,'coordinates':[value]})
                              for i,value in enumerate(first['axes'][0]['values'])]
        report['mesh_comparison']=mesh_report(registered_cases,criteria,report['complete'])
    return report
