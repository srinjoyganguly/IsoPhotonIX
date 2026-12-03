"""Check native grating identities and receiver coordinates before comparing any observables."""
import hashlib
from pathlib import Path

import numpy as np

# The first acquisition used the preceding TE-only receiver in Git commit 4c0143e.
TE_RECEIVER = '8413536037d9eb0fe2e77839961b13c3db1de6561b6c7255e56a2458dcc8f897'
VECTOR_RECEIVER = '46e893c70e35d579e0a9ff016475caf2b6eae9d4c81927e3646beb291f3d687b'

def source_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require_finite(value, shape, name):
    array = np.asarray(value)
    if array.shape != tuple(shape) or array.dtype.kind not in 'biufc' or not np.isfinite(array).all():
        raise ValueError(f'Wrong shape, type or nonfinite native data in {name}.')
    return array


def check_periodic_receiver(data, protocol_hash, *, case, wavelength_um, period_um, thickness_um,
                            top_index, polarization, mesh, windows, implementation):
    legacy = implementation == TE_RECEIVER
    allowed = {TE_RECEIVER, VECTOR_RECEIVER} if polarization == 'TE' else {VECTOR_RECEIVER}
    if (implementation not in allowed or data['implementation_sha256'] != implementation
            or data['protocol_sha256'] != protocol_hash or data['case'] != case
            or data.get('polarization', 'TE' if legacy else None) != polarization
            or data['wavelength_um'] != wavelength_um or data['cells_per_period'] != mesh
            or data['settling_windows_um_c'] not in windows or data['device'] != 'CPU'
            or data['meep_version'] != '1.35.0'):
        raise ValueError('Native case, protocol, receiver implementation, placement or acquisition differs.')
    pitch = period_um / mesh
    if (not np.isclose(data['actual_period_um'], period_um, rtol=0, atol=1e-12)
            or not np.isclose(data['cells_per_um'], 1/pitch, rtol=1e-12, atol=0)
            or list(data['grid_xy']) != [mesh, round(6.4/pitch)]):
        raise ValueError('The measured period, grid or mesh pitch differs from the registered design.')
    half = int(np.floor(top_index * period_um / min(wavelength_um)))
    orders = list(range(-half,half+1))
    if data['orders'] != orders or set(data['stages']) != {'reference','device'}:
        raise ValueError('Missing native diffraction orders, incident reference or device.')
    n = len(wavelength_um)
    for key in ('r_real','r_imag','t_real','t_imag','order_R','order_T'):
        require_finite(data[key], (n,len(orders)), key)
    for key in ('flux_R','flux_T','reference_backward_to_forward'):
        require_finite(data[key], (n,), key)
    for role, stage in data['stages'].items():
        require_finite(stage['dft_drift'], (n,), role+' DFT drift')
        for part in ('real','imag'):
            require_finite(data['native_modal_fields'][role][part], (2,2,n,len(orders)), role+' '+part)
    rear = thickness_um / 2
    monitor = rear + .5 if polarization == 'TM' else 1.10
    # Native monitor locations are rounded using the independently registered mesh.
    fixed = {'source':-round(2.05/pitch)*pitch, 'front':-rear, 'rear':rear,
             'incident_monitor':-round(monitor/pitch)*pitch, 'transmission_monitor':round(monitor/pitch)*pitch}
    actual = data['physical_planes_um']
    if actual.keys() != fixed.keys() or any(not np.isclose(actual[k],v,rtol=0,atol=1e-12) for k,v in fixed.items()):
        raise ValueError('Native incident, receiver or deembedding planes differ from the registered geometry.')


def check_slant_receiver(data, spec, case, protocol_hash):
    # The otherwise identical measurement file used one or two terminal newlines.
    src = Path(__file__).with_name('measure_ansys_slant.py').read_bytes().rstrip(b'\n')
    allowed = {hashlib.sha256(src+b'\n'*count).hexdigest() for count in (1,2)}
    mesh = data['cells_per_period']
    if (data['schema'] != 'isophotonix-independent-ansys-slant-native' or data['case'] != case
            or data['protocol_sha256'] != protocol_hash or data['procedure_sha256'] not in allowed
            or data['period_um'] != spec['period_um'] or data['wavelength_um'] != spec['wavelength_um']
            or data['orders'] != [-1,0,1] or mesh not in spec['native']['cells_per_period']
            or data['windows_um_c'] not in ([80,20],[160,40],[320,80])
            or data['device'] != 'Meep CPU' or data['native_version'] != '1.35.0'
            or data['configured_subpixel_averaging'] is not True):
        raise ValueError('Native slanted grating, media protocol, receiver implementation or stage differs.')
    pitch = spec['period_um'] / mesh
    if not np.isclose(data['resolution_per_um'], 1/pitch, rtol=1e-12, atol=0):
        raise ValueError('Slanted-grating native pitch differs.')
    pos = data['source_and_planes_um']
    expected = dict(front=-case['height_um']/2, rear=case['height_um']/2,
                    source=-round(.78/pitch)*pitch, left=-round(.48/pitch)*pitch, right=round(.48/pitch)*pitch)
    if pos.keys() != expected.keys() or any(not np.isclose(pos[k],v,rtol=0,atol=1e-12) for k,v in expected.items()):
        raise ValueError('Slanted-grating phase reference planes differ.')
    for part in ('real','imag'):
        require_finite(data['complex_receiver'][part], (2,2,2,3), 'native '+part)
    for key, medium in (('r',spec['index_top']), ('t',spec['index_bottom'])):
        field = require_finite(data[key+'_real'],(3,),key)+1j*require_finite(data[key+'_imag'],(3,),key)
        q = np.sqrt((medium**2-(np.asarray(data['orders'])*spec['wavelength_um']/spec['period_um'])**2).astype(complex))
        power = require_finite(data['order_'+key.upper()], (3,), key+' power')
        if not np.allclose(power, q.real * abs(field)**2 / spec['index_top'], rtol=1e-12, atol=1e-14):
            raise ValueError('Native normalized power disagrees with the registered exterior index.')
    for name in ('flux_R','flux_T','max_final_dft_drift','lossless_flux_error'):
        require_finite(data[name], (), name)
    if set(data['stages']) != {'air-reference','slanted-device'} or any(
            s['physical_cells'][0] != mesh or s['timesteps'] <= 0 for s in data['stages'].values()):
        raise ValueError('Missing independent reference or device grid.')
    stage_drift = max(s['dft_drift'] for s in data['stages'].values())
    if not np.allclose([abs(1-data['flux_R']-data['flux_T']),stage_drift],
                       [data['lossless_flux_error'],data['max_final_dft_drift']],rtol=1e-12,atol=1e-14):
        raise ValueError('Native flux closure or time-window summary disagrees with its stages.')
