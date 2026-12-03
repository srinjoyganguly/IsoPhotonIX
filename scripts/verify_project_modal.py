"""Exercise an editable finite-height gap through the normal project API and standalone exports.

Run with the project Python. The state directory is isolated from the user's run history.
Acquisition registers a new immutable job and saves the exact completed-job code export.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked(response):
    if not response.is_success:
        raise RuntimeError(f'HTTP {response.status_code}: {response.text[:1800]}')
    return response


def acquire(args):
    from backend.runtime import interpreter
    from backend.study3d import parse_study
    native = parse_study(read(args.baseline / 'config.json')).model_dump()
    expected = read(args.protocol)
    solver, device = native['solver'], native['device']
    require((solver, device) == (expected['solver'], expected['device']), 'Protocol target differs from native reference.')
    require(native['device_kind'] == 'gap' and native['gap_um'] == .375, 'Expected the archived 0.375 µm gap.')
    worker = Path(interpreter(solver, device)).absolute()
    require(worker.is_file(), 'Explicitly registered solver interpreter is missing.')
    args.state.mkdir(parents=True, exist_ok=False)
    os.environ[f'{solver.upper()}_PYTHON'] = str(worker)
    os.environ['ISOPHOTONIX_DATA_DIR'] = str(args.state)
    from backend.app import app, manager
    from fastapi.testclient import TestClient
    require(manager.directory.resolve() == args.state / 'runs', 'Run store did not bind to the requested isolated state.')
    started = time.perf_counter()
    with TestClient(app) as client:
        starter = {**native, 'gap_um': .25}
        project = checked(client.post('/api/projects/validate', json=starter)).json()
        require(project['schema_version'] == 2, 'Expected canonical modal-project schema v2.')
        study = project['studies'][0]
        select = f"/api/projects/{study['id']}"
        by_id = {obj['id']: obj for obj in project['geometry']['objects']}
        domain_x = project['geometry']['domain']['x']
        gap = native['gap_um']
        length = (domain_x - gap) / 2
        for direction, object_id in zip((-1, 1), study['settings']['core_object_ids'], strict=True):
            obj = by_id[object_id]
            obj['size']['x'] = length
            obj['position']['x'] = direction * (gap + length) / 2
        config = checked(client.post(select + '/config', json=project)).json()
        require(config == native, 'Compiled edited scene differs from the full normalized archived configuration.')
        job = checked(client.post(select + '/jobs', json=project)).json()
        job_id = job['id']
        output = manager.directory / job_id
        print(f'Admitted {solver}/{device} job {job_id} to {output}', flush=True)
        require(read(output / 'project.json') == project, 'Saved project differs from submitted project.')
        require(digest(output / 'project.json') == job['project']['sha256'], 'Immutable project digest mismatch.')
        reopened = checked(client.post('/api/projects/validate', json=read(output / 'project.json'))).json()
        require(reopened == project, 'Reopening altered the project.')
        # Compile an independent edit after submission; it cannot alter the saved job.
        later = copy.deepcopy(project)
        later['name'] = 'Post-submission change'
        checked(client.post(select + '/config', json=later))
        write(args.state / 'acquisition.json', {'job': job_id, 'protocol_sha256': digest(args.protocol),
              'baseline_config_sha256': digest(args.baseline / 'config.json'),
              'initial_gap_um': .25, 'edited_gap_um': gap, 'project_sha256': job['project']['sha256']})
        while time.perf_counter() - started < args.timeout:
            result = checked(client.get(f'/api/jobs/{job_id}')).json()
            if result['status'] == 'completed':
                break
            if result['status'] not in ('queued', 'running'):
                raise RuntimeError(f"{result['status']}: {result['error']}")
            time.sleep(2)
        else:
            checked(client.post(f'/api/jobs/{job_id}/cancel'))
            raise TimeoutError('Modal project timed out.')
        require(read(output/'config.json') == native and read(output/'project.json') == project, 'Immutable job changed.')
        save_completed(client,args.state,job_id)
        print(f'Completed {solver}/{device} project job {job_id}.', flush=True)


def finish(args):
    """Resume the two downloads after a completed native job without repeating its physics."""
    os.environ['ISOPHOTONIX_DATA_DIR'] = str(args.state)
    from backend.app import app, manager
    from fastapi.testclient import TestClient
    require(manager.directory.resolve() == args.state / 'runs', 'Run store binding differs.')
    record = read(args.state/'acquisition.json')
    job_id = record['job']
    with TestClient(app) as client:
        job = checked(client.get(f'/api/jobs/{job_id}')).json()
        require(job['status'] == 'completed', 'Only a completed original job can be exported.')
        save_completed(client, args.state, job_id)


def save_completed(client, state, job_id):
    spectrum = checked(client.get(f'/api/jobs/{job_id}/sparameters')).json()
    spectrum_path = state/'spectrum-api.json'
    if spectrum_path.exists():
        require(read(spectrum_path) == spectrum, 'Previous API spectrum changed.')
    else:
        write(spectrum_path, spectrum)
    code = checked(client.get(f'/api/jobs/{job_id}/reproduce')).content
    bundle = state/'completed-job.zip'
    if not bundle.exists():
        with bundle.open('xb') as stream:
            stream.write(code)
    else:
        # ZIP build timestamps may vary. Existing bundle manifest and hashes are audited at replay.
        from zipfile import ZipFile
        import io
        with ZipFile(bundle) as old, ZipFile(io.BytesIO(code)) as current:
            require(set(old.namelist()) == set(current.namelist()) and all(
                old.read(name) == current.read(name) for name in old.namelist()
                if name != 'manifest.json'), 'Re-export content differs.')
    receipt = state/'acquired.json'
    if not receipt.exists():
        write(receipt, {'job':job_id,'bundle_sha256':digest(bundle)})


def replay(args):
    """Execute the exported files unmodified using the registered solver and explicit controller."""
    import subprocess
    import zipfile
    from backend.runtime import interpreter
    protocol = read(args.protocol)
    record = read(args.state/'acquisition.json')
    job = args.state/'runs'/record['job']
    package = args.state/'completed-job.zip'
    require(digest(package) == read(args.state/'acquired.json')['bundle_sha256'], 'Export digest changed.')
    require(record['protocol_sha256'] == digest(args.protocol), 'Qualification protocol differs from registration.')
    solver, device = protocol['solver'], protocol['device']
    worker = Path(interpreter(solver, device)).absolute()
    controller = args.notebook_python.absolute()
    require(worker.is_file() and controller.is_file(), 'Registered worker and notebook controller must exist.')
    for kind in ('python','notebook'):
        receipt = args.state / (kind+'-replay.json')
        if receipt.exists():
            require(read(receipt)['bundle_sha256'] == digest(package), 'Cached replay belongs to a different bundle.')
            continue
        directory = args.state/('export-'+kind)
        directory.mkdir(exist_ok=False)
        with zipfile.ZipFile(package) as archive:
            require(archive.read('project.json') == (job/'project.json').read_bytes(), 'Export project snapshot differs.')
            require(json.loads(archive.read('config.json')) == read(job/'config.json'), 'Export config differs.')
            archive.extractall(directory)
        env = {**os.environ, f'{solver.upper()}_PYTHON':str(worker),
              'ISOPHOTONIX_DATA_DIR':str(args.state), 'MPLBACKEND':'Agg'}
        env.pop('PYTHONPATH', None)
        if kind == 'python':
            command = [str(controller), 'study.py', '--output', 'python-result', '--timeout', str(args.timeout)]
        else:
            command = [str(controller), str(Path(__file__).resolve()), '_notebook', '--state', str(directory),
                       '--timeout', str(args.timeout)]
        started = time.perf_counter()
        with (directory/'execution.log').open('x') as log:
            rc = subprocess.run(command, cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT,
                                timeout=args.timeout + 180).returncode
        if kind == 'notebook':
            results = list((directory/'output').glob('*/metadata.json'))
            require(len(results) == 1, f'Expected one newly computed notebook result. Inspect {directory}/execution.log')
            result = results[0].parent
        else:
            result = directory/'python-result'
        require((result/'reproduction-check.json').exists(), f'Export did not run to the comparison. Inspect {directory}/execution.log')
        audit = read(result/'reproduction-check.json')
        import numpy as np
        with np.load(result/'sparameters.npz') as current, np.load(job/'sparameters.npz') as original:
            maxdiff = float(np.max(abs(current['s']-original['s'])))
            same_masks = all(np.array_equal(current[key],original[key]) for key in ('valid_bin','mode_valid'))
        book = directory/'executed-study.ipynb'
        metadata = read(result/'metadata.json')
        saved = {k: v for k,v in audit.items() if k not in ('arrays','excluded','meaning','diagnostic_variations')}
        saved['diagnostic_variations_count'] = len(audit['diagnostic_variations'])
        saved.update({'bundle_sha256':digest(package), 'output_status':rc, 'wall_seconds':round(time.perf_counter()-started,4),
              'native_worker_seconds':metadata['total_seconds'],'result_path':str(result.relative_to(args.state)),
              'output_hashes':{p.name:digest(p) for p in sorted(result.glob('*.npz'))},
              'audit_sha256':digest(result/'reproduction-check.json'),'max_complex_s_abs_difference':maxdiff,
              'masks_identical':same_masks, 'timing':stage_timings(metadata)})
        if book.exists():
            cells = [c for c in read(book)['cells'] if c['cell_type'] == 'code']
            saved['notebook'] = {'sha256':digest(book),'executed_code_cells':len(cells),
                'all_cells_executed':all(c['execution_count'] is not None for c in cells),
                'rendered_png':any('image/png' in o.get('data',{}) for c in cells for o in c['outputs'])}
        write(receipt,saved)
        print(f'{kind} replay finished: physical_results_passed={audit["physical_results_passed"]}, return={rc}',flush=True)
        # Continue to the second route even when a numerical or diagnostic check returned nonzero.


def stage_timings(metadata):
    keys=('time_steps','elapsed_fs','total_seconds','compile_seconds','compute_seconds','gpu_compute_seconds',
          'cuda_event_compute_seconds','cuda_event_milliseconds','performance','settled')
    return {name:{key:stage[key] for key in keys if key in stage} for name,stage in metadata['settlement'].items()
            if name in ('reference_forward','device_forward','reference_reverse','device_reverse')}


def comparisons(primary, secondary):
    """Direct primary-minus-secondary spectra at matching wavelengths, without fitting phase."""
    import numpy as np
    from backend.sparameters import ENTRIES, PHASE_FLOOR
    x, y = primary['wavelength_um'], secondary['wavelength_um']
    # The two native APIs invert the common frequency grid with slightly different float64 rounding.
    require(x.shape == y.shape and np.all(abs(x-y) <= 4*np.spacing(np.maximum(x,y))),
            'Wavelength samples differ by more than four float64 ULPs.')
    valid = primary['valid_bin'] & secondary['valid_bin']
    require(valid.any(), 'No jointly valid bins.')
    comparisons = {}
    for name, row, col in ENTRIES:
        a, b = primary['s'][:,row,col], secondary['s'][:,row,col]
        phase_valid = valid & (abs(a)>PHASE_FLOOR) & (abs(b)>PHASE_FLOOR)
        angle = np.angle(a * b.conj())
        power_delta = abs(a)**2 - abs(b)**2
        comparisons[name] = {
            'power_difference':[float(x) if ok else None for x,ok in zip(power_delta,valid)],
            'wrapped_phase_difference_rad':[float(x) if ok else None for x,ok in zip(angle,phase_valid)],
            'max_power_abs_difference': float(max(abs(power_delta[valid]))),
            'max_complex_abs_difference':float(max(abs(a[valid]-b[valid])))}
    return {'valid_bin':valid.tolist(), 'max_wavelength_coordinate_roundoff_um':float(max(abs(x-y))), 'channels':comparisons}


def modal_phase_history(current_job, baseline_job):
    """Expose signed-mode normalizations from the two recorded implementations for interpreting historical failures."""
    import zipfile
    key = 'source/backend/adapters/meep_ports3d_adapter.py'
    records = {}
    for name, path in (('original',current_job),('historical',baseline_job)):
        with zipfile.ZipFile(path/'implementation.zip') as archive:
            source = archive.read(key)
        records[name] = {'source_sha256':hashlib.sha256(source).hexdigest(),
            'archived_overlap_expression':[line.strip() for line in source.decode().splitlines()
                                          if line.lstrip().startswith(('alpha = raw_alpha', 'direction_factor ='))]}
    return records


def summarize(args):
    import numpy as np
    from backend.sparameters import ENTRIES, stored_sparameters
    from backend.study3d import parse_study

    protocol = read(args.protocol)
    thresholds = protocol['acceptance']
    acquisition = read(args.state/'acquisition.json')
    require(digest(args.protocol) == acquisition['protocol_sha256'], 'Protocol changed since admission.')
    primary_job = args.state/'runs'/acquisition['job']
    cfg = read(primary_job/'config.json')
    require(args.baseline.name == protocol['same_target_reference'] and
            args.other_reference.name == protocol['other_solver_reference'], 'Reference identifiers differ from registration.')
    metadata = read(primary_job/'metadata.json')
    reference_metadata = read(args.other_reference/'metadata.json')
    baseline_cfg = parse_study(read(args.baseline/'config.json')).model_dump()
    other_cfg = parse_study(read(args.other_reference/'config.json')).model_dump()
    require(other_cfg['solver'] != cfg['solver'] and {**other_cfg, 'solver':cfg['solver'], 'device':cfg['device']} == cfg,
            'Expected identical physical settings with independent solver.')
    plane_keys = ('port_1_x_um','port_2_x_um','aperture_yz_um')
    require(all(metadata['ports'][k] == reference_metadata['ports'][k] for k in plane_keys),
            'Reference planes or modal apertures differ.')
    a = stored_sparameters(primary_job,metadata)
    baseline = stored_sparameters(args.baseline,read(args.baseline/'metadata.json'))
    other = stored_sparameters(args.other_reference,reference_metadata)
    historical = comparisons(a, baseline)
    independent = comparisons(a, other)
    s = a['s']
    api = read(args.state/'spectrum-api.json')
    require(all(np.array_equal(s[:,r,c], np.array(api['parameters'][name]['real']) +
                    1j*np.array(api['parameters'][name]['imag'])) for name,r,c in ENTRIES),
            'Public complex API coefficients differ from native samples.')
    replay_results = {k:read(args.state/(k+'-replay.json')) for k in ('python','notebook')}
    timings = stage_timings(metadata)
    modes = a['mode_valid']
    metrics = {'valid_bins':int(a['valid_bin'].sum()), 'valid_modes':int(modes.sum()),
        'settled_stages':sum(v['settled'] for v in timings.values()),
        'max_abs_reciprocity_difference':float(max(abs(s[:,0,1]-s[:,1,0]))),
        'max_column_modal_power':float(np.max(np.sum(abs(s)**2,axis=1))),
        'same_target_max_abs_s_difference':max(v['max_complex_abs_difference'] for v in historical['channels'].values()),
        'max_export_abs_s_difference':max(v['max_complex_s_abs_difference'] for v in replay_results.values()),
        'min_s11_power':float(np.min(abs(s[:,0,0])**2)), 'min_s21_power':float(np.min(abs(s[:,1,0])**2)),
        'largest_singular_value':float(np.max(np.linalg.svd(s,compute_uv=False)))}
    gates = {k:metrics[k] == thresholds[k] for k in ('valid_bins','valid_modes','settled_stages')}
    gates.update({k:metrics[k] <= thresholds[k] for k in ('max_abs_reciprocity_difference','max_column_modal_power',
                    'same_target_max_abs_s_difference','max_export_abs_s_difference')})
    gates.update({
        'exact_normalized_native_config':cfg == baseline_cfg == metadata['config'],
        'immutable_project_bytes_sha256':digest(primary_job/'project.json') == acquisition['project_sha256'] == read(primary_job/'job.json')['project']['sha256'],
        'solver':metadata['solver'] == thresholds['solver'],
        'actual_device':metadata['actual_device'] == thresholds['actual_device'],
        'finite_complex_s':bool(np.iscomplexobj(s) and np.isfinite(s).all()),
        'nontrivial_reflection_and_transmission':min(metrics['min_s11_power'],metrics['min_s21_power'])>1e-8,
        'export_matching_project_and_config':all(v['bundle_sha256'] == digest(args.state/'completed-job.zip') for v in replay_results.values()),
        'python_and_notebook_must_both_run_solver':all(v['output_status'] == 0 and v['native_worker_seconds'] > 0 and v['recorded_implementation_preserved'] and v['versions_match'] for v in replay_results.values()) and
            replay_results['notebook'].get('notebook',{}).get('all_cells_executed', False) and replay_results['notebook']['notebook']['rendered_png'],
        'export_all_valid_bins_identical':all(v['masks_identical'] for v in replay_results.values()),
        'physical_results_passed':all(v['physical_results_passed'] for v in replay_results.values())})
    require(set(gates) == set(thresholds), 'A preregistered acceptance criterion was omitted.')
    coefficients = {name:{'real':s[:,r,c].real.tolist(),'imag':s[:,r,c].imag.tolist()} for name,r,c in ENTRIES}
    files = ('config.json','project.json','implementation.zip','metadata.json','arrays.npz','sparameters.npz')
    report = {'schema':'isophotonix-project-modal-qualification-receipt-v1','job':acquisition['job'],
        'solver':cfg['solver'],'actual_device':metadata['actual_device'],'device_name':metadata.get('device_name'),
        'versions':metadata['versions'], 'protocol_sha256':digest(args.protocol),
        'configuration':cfg, 'recorded_field_shape_zyx':metadata['field_shape'],'wavelength_um':a['wavelength_um'].tolist(),
        'ports':{k:metadata['ports'].get(k) for k in (*plane_keys,'mode_gauge','phase_convention','normalization')},
        'other_solver_ports':{k:reference_metadata['ports'].get(k) for k in (*plane_keys,'mode_gauge','phase_convention','normalization')},
        'numerical_acceptance':gates,'numerical_acceptance_passed':all(gates.values()),'metrics':metrics,
        'complex_s':coefficients,'native_worker_seconds':metadata['total_seconds'],'stages':timings,
        'original_sha256':{name:digest(primary_job/name) for name in files},
        'same_target_baseline':{'job':args.baseline.name,'sparameters_sha256':digest(args.baseline/'sparameters.npz'),**historical},
        'independent_solver_baseline':{'job':args.other_reference.name,'sparameters_sha256':digest(args.other_reference/'sparameters.npz'),**independent},
        'replays':replay_results}
    if cfg['solver'] == 'meep':
        report['meep_phase_convention_source_audit'] = modal_phase_history(primary_job,args.baseline)
    write(args.receipt,report)
    print(f'Wrote {args.receipt} with {sum(gates.values())}/{len(gates)} registered acceptance checks passing.')
    if not all(gates.values()):
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['acquire','finish','replay','_notebook','summarize'])
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--state', required=True, type=Path)
    parser.add_argument('--timeout', type=int, default=2400)
    parser.add_argument('--notebook-python', type=Path, default=ROOT/'.local/notebook-qa/bin/python')
    parser.add_argument('--other-reference', type=Path)
    parser.add_argument('--receipt', type=Path)
    args = parser.parse_args()
    args.state = args.state.resolve()
    if args.action == '_notebook':
        from verify_design_exports import execute_notebook
        execute_notebook(args.state,'study.ipynb', timeout=args.timeout)
    elif args.action == 'acquire':
        acquire(args)
    elif args.action == 'finish':
        finish(args)
    elif args.action == 'replay':
        replay(args)
    else:
        summarize(args)


if __name__ == '__main__':
    main()
