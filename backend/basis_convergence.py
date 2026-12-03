"""Measure convergence of native propagating diffraction channels across registered Fourier bases."""
import hashlib
import json
from pathlib import Path

from .basis_math import Criteria, compare_pair, decision

from .archive_io import open_artifact
from .parameter_sweep import digest
from .periodic_results import measured_arrays
from .solver_environment import native_target_matches
from .sweep_replay import check_case_inputs
from .sweep_results import records


def native_case(folder, job, ticket, axes):
    config = job['config']
    if digest(config) != ticket['config_sha256'] or ticket['coordinates'] != [config['half_orders']]:
        raise ValueError('The stored refinement coordinate differs from the physical input.')
    with open_artifact(folder/'config.json') as stream:
        if json.load(stream) != config:
            raise ValueError('The input file differs from the queued study.')
    with open_artifact(folder/'project.json') as stream:
        check_case_inputs(axes, ticket, json.load(stream), config, job['project'])
    meta, arrays = measured_arrays(folder, config)
    snapshot = meta.get('implementation_snapshot', {})
    if snapshot.get('filename') != 'implementation.zip' or not meta.get('array_sha256'):
        raise ValueError('A measured refinement needs checksummed native arrays and numerical source.')
    with open_artifact(folder/'implementation.zip') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != snapshot.get('sha256'):
            raise ValueError('Recorded numerical source does not match the stored implementation.')
    component = 'Hy' if config['study_type'] == 'periodic-tm' else 'Ey'
    if (not native_target_matches(config, meta) or meta.get('precision') != 'complex128'
            or meta.get('field_component') != component or meta.get('source', {}).get('incidence_deg') != config['incidence_deg']):
        raise ValueError('A native refinement used a different device, polarization, precision or incidence.')
    tm = component == 'Hy'
    expected_source = {'type':'unit-amplitude monochromatic plane wave per wavelength',
                       'incidence_deg':config['incidence_deg'], 'polarization':('TM, Hy' if tm else 'TE, Ey') + ' along invariant bars'}
    expected_normalization = ('Unit incident magnetic amplitude; order power uses real(q/n²) relative to the incident medium.'
                              if tm else 'Unit incident electric amplitude; order power uses real(q) relative to the incident medium.')
    if (meta.get('reference_planes') != 'Complex reflected amplitude at the front face; transmitted amplitude at the rear face.'
            or meta.get('boundaries') != {'x':'Bloch periodic','z':'outgoing homogeneous half-spaces','y':'invariant'}
            or meta.get('source') != expected_source or meta.get('normalization') != expected_normalization):
        raise ValueError('The saved diffraction planes, boundary conditions or amplitude normalization differ from this comparison.')
    experiment = {k:v for k,v in config.items() if k != 'half_orders'}
    conventions = {k:meta[k] for k in ('source', 'boundaries', 'normalization', 'reference_planes', 'precision', 'field_component', 'versions', 'actual_device')}
    identity = digest([experiment, snapshot['sha256'], conventions])
    return {'job_id':job['id'], 'half_orders':config['half_orders'], 'basis_size':2*config['half_orders']+1,
            'array_sha256':meta['array_sha256'], 'implementation_sha256':snapshot['sha256'],
            'actual_device':meta['actual_device'], 'timings':meta.get('timings', {})}, identity, arrays


def stability_report(manager, request_id, criteria=None):
    return analyze_rows(manager.directory, records(manager, request_id), request_id, criteria)


def analyze_rows(directory, rows, request_id, criteria=None):
    limits = Criteria.model_validate({} if criteria is None else criteria)
    ticket = rows[0][1]
    axes = ticket['axes']
    if (ticket.get('sampling', {'kind':'cartesian'}).get('kind') != 'cartesian' or len(axes) != 1
            or axes[0]['parameter'] != 'half_orders' or axes[0].get('objects')):
        raise ValueError('Choose a Cartesian sweep of the Fourier half-orders alone.')
    levels = axes[0]['values']
    if not 3 <= len(levels) <= 8 or levels != sorted(set(levels)):
        raise ValueError('Use three to eight distinct Fourier half-orders in increasing order.')
    suite = []
    previous = identity = None
    pairs = []
    complete = len(rows) == len(levels)
    base = rows[0][0]['config']
    if base.get('study_type') not in ('periodic-te','periodic-tm') or base['solver'] != 'fourier-modal':
        raise ValueError('Choose a periodic TE or TM diffraction project.')
    for job, registered in rows:
        idx = registered['index']
        level = int(levels[idx])
        if job['config'].get('half_orders') != level:
            raise ValueError('Registered basis differs from the submitted input.')
        if job['status'] != 'completed':
            complete = False
            previous = None
            suite.append({'job_id':job['id'], 'status':job['status'], 'half_orders':level})
            continue
        info, native_identity, arrays = native_case(Path(directory)/job['id'], job, registered, axes)
        if identity is None:
            identity = native_identity
        elif native_identity != identity:
            raise ValueError('Geometry, wavelengths, numerical source, versions, device or phase convention changed between refinements.')
        suite.append({**info, 'status':'completed'})
        if previous is not None and previous[0]+1 == idx:
            pairs.append(compare_pair(base, previous[1], arrays, limits))
        previous = (idx, arrays)
    status, recommended = decision(pairs, complete)
    return {'schema':'isophotonix-fourier-basis-convergence-v1', 'request_id':str(request_id),
            'plan_sha256':ticket['plan_sha256'], 'comparison_identity_sha256':identity,
            'status':status, 'criteria':limits.model_dump(), 'recommended_half_orders':recommended,
            'solver':base['solver'], 'device':base['device'], 'study_type':base['study_type'], 'complete':complete,
            'cases':suite, 'pairs':pairs, 'scope':'Adjacent changes across all propagating reflected and transmitted channels at the native wavelengths. The recommendation covers Fourier truncation at the fixed geometry, material model and layer slicing.'}
