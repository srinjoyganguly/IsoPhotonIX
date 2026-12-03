"""Compare two saved fitted-silicon simulations at their native samples, offline."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'docs/verification/fitted-ridge-target-protocol.json'


def read_json(path):
    return json.loads(path.read_bytes())


def native_run(root, target, stack):
    receipt = read_json(ROOT / f'docs/verification/material-library-fdtdx-{target}.json')
    folder = root / 'studio/runs' / receipt['job_id']
    archive = folder / 'arrays.npz'
    metadata = read_json(folder / 'metadata.json')
    project = read_json(folder / 'project.json')
    bundle = root / 'exports' / f'fdtdx-{target}-replay.zip'
    if sha256(bundle.read_bytes()).hexdigest() != receipt['replay_sha256']:
        raise ValueError(f'{target} portable bundle digest changed.')
    with ZipFile(bundle) as z:
        raw_sha = sha256(archive.read_bytes()).hexdigest()
        if sha256(z.read('reference/arrays.npz')).hexdigest() != raw_sha:
            raise ValueError(f'{target} live result differs from its immutable exported reference.')
        if json.loads(z.read('config.json')) != metadata['config']:
            raise ValueError(f'{target} exported configuration differs from live results.')
    if metadata['actual_device'] != {'cpu':'cpu:0','gpu':'cuda:0'}[target]:
        raise ValueError(f'Expected explicit physical {target} execution.')
    samples = stack.enter_context(np.load(archive, allow_pickle=False))
    return metadata, project, samples, {'job_id':receipt['job_id'],'native_arrays_sha256':raw_sha,
        'completed_bundle_sha256':receipt['replay_sha256'],'actual_device':metadata['actual_device'],
        'hardware':metadata['device_name'],'versions':metadata['versions'],
        'compile_s':metadata['performance']['compile_seconds'],
        'synchronized_evolution_s':metadata['performance']['synchronized_step_seconds'],
        'cuda_event_elapsed_s':metadata['performance']['cuda_event_elapsed_seconds']}


def discrepancy(cpu, gpu):
    x = cpu.astype(np.float64)
    y = gpu.astype(np.float64)
    if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Unmatched or nonfinite native arrays.')
    difference = y - x
    peak = float(np.max(np.abs(x)))
    norm = float(np.linalg.norm(x.ravel()))
    if norm == 0:
        raise ValueError('A zero reference component has no relative field discrepancy.')
    maximum = float(np.max(np.abs(difference)))
    return {'max_absolute':maximum,'peak_cpu':peak,'relative_to_cpu_peak':maximum/peak,
            'relative_l2':float(np.linalg.norm(difference.ravel())/norm)}


def compare(data):
    gates = read_json(PROTOCOL)['gates']
    with ExitStack() as stack:
        c, cp, a, cpu = native_run(data,'cpu',stack)
        g, gp, b, gpu = native_run(data,'gpu',stack)
        cfg = c['config'].copy()
        other = g['config'].copy()
        if (cfg.pop('device') != 'cpu' or other.pop('device') != 'gpu' or cfg != other
                or cp['material_library'] != gp['material_library']
                or c['source']['position_um'] != g['source']['position_um']
                or c['field_probe'] != g['field_probe'] or c['time_steps'] != g['time_steps']
                or c['versions'] != g['versions'] or set(a.files) != set(b.files)):
            raise ValueError('The original native runs do not describe the same physical study.')
        source_keys = ('type', 'requested_um', 'position_um', 'wavelength_um', 'startup_periods')
        if (any(c['source'][k] != g['source'][k] for k in source_keys)
                or c['actual_duration_fs'] != g['actual_duration_fs']
                or c['field_components'] != g['field_components']
                or any(a[key].shape != b[key].shape or a[key].dtype != b[key].dtype for key in a.files)):
            raise ValueError('Native component labels, sampling, precision or source waveform do not match.')
        vectors = {}
        coordinates = []
        for key in a.files:
            if key in ('raw_fields','fields'):
                for j,component in enumerate(c['field_components']):
                    vectors[f'{key}/{component}'] = discrepancy(a[key][j],b[key][j])
            elif key=='probe_electric':
                for j,component in enumerate(c['field_components']):
                    vectors['probe/'+component] = discrepancy(a[key][:,j],b[key][:,j])
            elif key=='field':
                vectors[key] = discrepancy(a[key],b[key])
            else:
                if a[key].dtype != b[key].dtype or not np.array_equal(a[key],b[key]):
                    raise ValueError(f'Native physical coordinate or material differs for {key}.')
                coordinates.append(key)
        times = a['probe_times_fs']
        wavelength = cfg['wavelength_um']
        phase = np.exp(2j*np.pi*.299792458*times/wavelength)[:,None]
        def coefficient(trace):
            return np.sum(np.diff(times)[:,None]*(trace[:-1]*phase[:-1]+trace[1:]*phase[1:])/2,axis=0)
        x,y=coefficient(a['probe_electric']),coefficient(b['probe_electric'])
        valid=(np.abs(x)>=gates['phase_floor_fraction']*max(np.abs(x))) & (np.abs(y)>=gates['phase_floor_fraction']*max(np.abs(y)))
        channels={}
        for j,name in enumerate(c['field_components']):
            channels[name]={'cpu_integral':[float(x[j].real),float(x[j].imag)],
                'gpu_integral':[float(y[j].real),float(y[j].imag)],'phase_valid':bool(valid[j]),
                'gpu_minus_cpu_phase_rad':float(np.angle(y[j]*np.conj(x[j]))) if valid[j] else None}
        passed={'all_raw_probe_and_display_components_l2':all(v['relative_l2']<=gates['relative_l2_max'] for v in vectors.values()),
                'all_raw_probe_and_display_components_peak_error':all(v['relative_to_cpu_peak']<=gates['peak_normalized_max_abs'] for v in vectors.values()),
                'eligible_probe_phases':bool(valid.any()) and all(abs(r['gpu_minus_cpu_phase_rad'])<=gates['max_phase_difference_rad'] for r in channels.values() if r['phase_valid'])}
        return {'schema':'isophotonix-fitted-ridge-native-targets','version':1,'protocol_sha256':sha256(PROTOCOL.read_bytes()).hexdigest(),
            'material_fit_sha256':cp['material_library'][0]['material_sha256'],'wavelength_um':wavelength,
            'grid_xyz':c['geometry_translation']['grid'],'cell_count':c['performance']['cells'],'time_steps':c['time_steps'],
            'duration_fs':c['actual_duration_fs'],'requested_source_um':cfg['source_um'],'actual_source_um':c['source']['position_um'],
            'probe_um':cfg['field_probe_um'],'native_samples':int(times.size),'cpu':cpu,'gpu':gpu,
            'geometry_material_coordinates_and_timestamps_bitwise_equal':coordinates,'field_differences':vectors,
            'probe_fourier_integral_arbitrary_field_fs':channels,'gates':passed,'passed_all':all(passed.values())}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True,help='Local material-library acquisition and export directory')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=compare(args.data)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['gates'])
