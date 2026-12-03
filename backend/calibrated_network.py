"""Load native multiport calibration records and compose physical hierarchies."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .compact_network import PHASE_CONVENTION, _id, _model, _name, _number, solve_circuit


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _identity(document):
    body = json.dumps(document, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(body).hexdigest()


def model_from_calibration(directory):
    """Reconcile a settled Meep acquisition with its native complex arrays, one launch per port."""
    root = Path(directory)
    report_path, config_path = root/'report.json', root/'config.json'
    report = json.loads(report_path.read_bytes())
    cfg = json.loads(config_path.read_bytes())
    names = report['ports']
    if (report['solver'] != 'Meep' or report['phase_convention_version'] != 2
            or not report['full_matrix'] or not report['all_stages_settled'] or not report['passed']
            or report['input_ports'] != names or cfg['input_ports'] != names
            or cfg['model'] != report['model'] or cfg['resolution'] != report['resolution']
            or cfg['version'] != report['version'] or not 1 <= len(names) <= 8):
        raise ValueError('Supply a complete settled Meep power-normalized matrix with its matching configuration.')
    names = [_id(name) for name in names]
    geometry = cfg['model']
    if names != [p['name'] for p in geometry['ports']]:
        raise ValueError('Recorded port order differs from the physical monitor order.')
    arrays_path = root/'arrays.npz'
    if file_sha256(arrays_path) != report['arrays_sha256']:
        raise ValueError('Native S-parameter archive checksum differs.')
    with np.load(arrays_path, allow_pickle=False) as archive:
        frequencies, scattering = archive['frequency_per_um'], archive['s']
    count, bins = len(names), len(frequencies)
    if scattering.shape != (bins,count,count) or not np.all(np.isfinite(scattering)):
        raise ValueError('Invalid native complex matrix dimensions or values.')
    pairs = np.asarray(report['s'],dtype=float)
    if (pairs.shape != scattering.shape+(2,) or not np.array_equal(scattering,pairs[...,0]+1j*pairs[...,1])
            or np.any(frequencies<=0) or not np.allclose(1/frequencies,report['wavelength_um'],rtol=1e-13,atol=0)):
        raise ValueError('Native matrix, wavelengths or port order disagree with the signed report.')
    order = np.argsort(1/frequencies)
    profile = 'rect-'+_identity({k:geometry[k] for k in ('height','width','core_index','cladding_index')})[:24]
    rows = []
    for j, (name, port) in enumerate(zip(names,geometry['ports'],strict=True)):
        path = root/(name+'-monitors.npz')
        if file_sha256(path) != report['native_monitor_sha256'][path.name]:
            raise ValueError('A native field archive differs from its calibration receipt.')
        with np.load(path,allow_pickle=False) as monitor:
            required = {'reference_E','reference_H'} | {f'port{i}_{c}' for i in range(1,count+1) for c in 'EH'}
            if not required <= set(monitor.files):
                raise ValueError('Missing independent electric or magnetic port data.')
            if not np.array_equal(monitor['s'],scattering[:,:,j]):
                raise ValueError('Per-excitation complex fields disagree with the assembled matrix.')
            neff = monitor['neff_reference']*port['inward_sign']
            if (np.iscomplexobj(neff) and np.any(neff.imag!=0)) or np.any(neff.real<=0):
                raise ValueError('Only passive propagating real-index calibration modes are supported.')
            rows.append(dict(name=name, outward='-x' if port['inward_sign']==1 else '+x', profile_id=profile,
                             reference_plane_um=port['x'],center_y_um=port['y'],neff_real=neff.real[order].tolist(),neff_imag=[0.]*bins))
    source = dict(kind='native-calibration',label=f"Meep {report['version']} on {report['actual_device']}",
                  config_sha256=file_sha256(config_path),sparameters_sha256=report['arrays_sha256'],
                  metadata_sha256=file_sha256(report_path),implementation_sha256=cfg['numerical_sha256'])
    model = dict(schema='isophotonix-compact-model',schema_version=1,name=report['case'],basis_id='meep-signed-Ey-2',
                 normalization='unit-modal-power',phase_convention=PHASE_CONVENTION,ports=rows,source=source,
                 wavelength_um=(1/frequencies[order]).tolist(),valid_bin=[report['valid_bins'][i] for i in order],
                 s_real=scattering.real[order].tolist(),s_imag=scattering.imag[order].tolist())
    _model(model)
    return model


def reduce_hierarchy(network, placements_um, *, name='Measured subcircuit'):
    """Compose internal connections and move the surviving planes into their common parent coordinates."""
    result = solve_circuit(network)
    _name(name)
    instances = {instance['id']:network['models'][instance['model']] for instance in network['instances']}
    if not isinstance(placements_um,dict) or set(placements_um)!=set(instances):
        raise ValueError('Specify the x origin in µm of every child in its parent cell.')
    for origin in placements_um.values():
        _number(origin,-1e6,1e6,'Child origin in µm')

    def endpoint(ep):
        instance, port_name = ep
        port = next(p for p in instances[instance]['ports'] if p['name']==port_name)
        return port, port['reference_plane_um']+placements_um[instance]

    for connection in network['connections']:
        port, a = endpoint(connection['a'])
        _, b = endpoint(connection['b'])
        expected = (b-a)*(1 if port['outward']=='+x' else -1)
        if abs(expected-connection['length_um']) > 1e-8:
            raise ValueError('Internal physical plane separation differs from the specified connector length.')
    ports = []
    for external in network['external_ports']:
        port, plane = endpoint(external['endpoint'])
        ports.append({**port,'name':external['name'],'reference_plane_um':plane})
    bases = {p['basis_id'] for p in result['external_reference_planes']}
    if len(bases)!=1:
        raise ValueError('All external ports of a reusable compact model must share a defined phase basis.')
    model = dict(schema='isophotonix-compact-model',schema_version=1,name=name,basis_id=bases.pop(),
                 normalization='unit-modal-power',phase_convention=PHASE_CONVENTION,ports=ports,
                 source=dict(kind='circuit-reduction',label=name,config_sha256=_identity(network),
                             project_sha256=_identity(placements_um)),
                 **{k:result[k] for k in ('wavelength_um','valid_bin','s_real','s_imag')})
    _model(model)
    return model


def compare_hierarchy(network, direct_model, placements_um, *, power_tolerance=.035, complex_tolerance=.06,
                      phase_tolerance_rad=.12, weak_power_threshold=.02, weak_complex_tolerance=.04):
    from .direct_circuit import _limits, compare_matrices
    limits=_limits(power_tolerance,complex_tolerance,phase_tolerance_rad,weak_power_threshold,weak_complex_tolerance)
    predicted=reduce_hierarchy(network,placements_um)
    _model(direct_model)
    source=direct_model['source']
    if source['kind']!='native-calibration':
        raise ValueError('Compare against an independent full-device electromagnetic calibration.')
    for child in network['models'].values():
        other=child['source']
        if (other['kind']!='native-calibration' or other['sparameters_sha256']==source['sparameters_sha256']
                or other['config_sha256']==source['config_sha256']):
            raise ValueError('The validation comparison requires separately measured native child and full-device geometries.')
    if predicted['basis_id']!=direct_model['basis_id'] or len(predicted['ports'])!=len(direct_model['ports']):
        raise ValueError('Direct reference has a different basis or port count.')
    for a,b in zip(predicted['ports'],direct_model['ports'],strict=True):
        if (any(a[k]!=b[k] for k in ('name','outward','profile_id'))
                or any(k not in a or k not in b or abs(a[k]-b[k])>1e-8 for k in ('reference_plane_um','center_y_um'))):
            raise ValueError('External port names, cross sections, directions or physical positions differ.')
        for k in ('neff_real','neff_imag'):
            if len(a[k])!=len(b[k]) or not np.allclose(a[k],b[k],rtol=0,atol=1e-6):
                raise ValueError('External mode-index calibration differs.')
    names=[p['name'] for p in direct_model['ports']]
    direct=solve_circuit(dict(schema='isophotonix-circuit',schema_version=1,models={'full':direct_model},
                      instances=[{'id':'all','model':'full'}],connections=[],
                      external_ports=[{'name':n,'endpoint':['all',n]} for n in names]))
    span=np.ptp([p['reference_plane_um'] for p in predicted['ports']]).item()
    result=compare_matrices(solve_circuit(network),direct,direct_model,limits,span)
    result['external_ports']=names
    result['reference_planes_um']=[[p['reference_plane_um'],p['center_y_um']] for p in predicted['ports']]
    return result
