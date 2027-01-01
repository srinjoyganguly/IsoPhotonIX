"""Score source-bound finite-grating fields on common physical port planes."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from backend.dataset_catalog import required_report_bytes

from scripts.phase_component_comparison import compare, grating_measurement, optical_sfile
from scripts.qualify_fiber_apertures import PROTOCOL, ROOT, evaluate, sha


def read(path, cache, vendor, commercial):
    body = required_report_bytes(path)
    raw = json.loads(body)
    if raw['case_id'] != 'finite-grating-3d':
        raise ValueError('Expected an original finite-grating receipt.')
    name = raw.get('arrays_file', 'arrays.npz')
    if Path(name).name != name:
        raise ValueError('Expected a local array archive basename.')
    if (path.parent / name).exists():
        measured = grating_measurement(path)
    else:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            (base/'report.json').write_bytes(body)
            (base/name).symlink_to((cache/(raw['arrays_sha256']+'.npz')).resolve(strict=True))
            measured = grating_measurement(base/'report.json')
    aperture = evaluate(path, cache)
    wavelengths, s = measured['w'], measured['s']
    geometry = measured['vendor']
    np.testing.assert_allclose(wavelengths, commercial[geometry]['wavelength_um'], rtol=0, atol=1e-12)
    target = (commercial['tidy3d']['coupling'] if geometry=='tidy3d'
              else commercial['lumerical']['samples']['S21']['power'])
    delta = abs(s[:,1])**2 - target
    valid = measured['valid'].astype(bool)
    windows = measured['return_windows']
    if windows is None:
        measured['phase_ok'][:,0] = False
    field_crops = aperture['crops']
    result = dict(geometry=geometry, mesh=measured['r'], material=aperture['material'],
                  wavelength_um=wavelengths.tolist(), valid_bins=valid.tolist(),
                  arrays_sha256=measured['sha'], receipt_sha256=hashlib.sha256(body).hexdigest(),
                  stages={}, planes=measured['info'],
                  native_S11_S21_real=s.real.tolist(), native_S11_S21_imag=s.imag.tolist(),
                  native_S11_S21_power=(abs(s)**2).tolist(),
                  phase_qualified=measured['phase_ok'].tolist(),
                  return_time_windows=windows['qualification'] if windows else None,
                  all_aperture_crops_pass=aperture['strict_all_crops_pass'],
                  max_crop_change={k:float(abs(np.array([c[k] for c in field_crops])).max())
                                   for k in ('guide_power_change','illumination_power_change','return_absolute_change')},
                  vendor_S21_power=target, vendor_delta_percentage_points=(100*delta).tolist(),
                  vendor_mean_abs_pp=float(abs(100*delta[valid]).mean()) if valid.any() else None,
                  vendor_power_pass=(valid & (abs(delta)<=.02)).tolist())
    for role, stage in raw['stages'].items():
        perf = stage['performance']
        keep = ('acquisition_id','device_kind','grid_shape','cells','steps','simulated_time_fs',
                'compile_seconds','synchronized_step_seconds','cuda_event_elapsed_seconds',
                'kernel_active_seconds','stage_through_steps_seconds')
        result['stages'][role] = {k:perf[k] for k in keep}
        result['stages'][role].update(source_eh_sha256=stage['source_eh_sha256'],
                                      source_delay_sha256=stage['source_time_offsets_sha256'],
                                      arrays_sha256=stage['arrays_sha256'], settled=stage['settled'])
    if geometry=='lumerical' and vendor is not None:
        ref, phase_valid, inside = optical_sfile(vendor,'grating',wavelengths)
        comparisons=compare('grating',s,ref,valid & inside,measured['phase_ok'] & phase_valid,
                            vendor=True,wavelengths=wavelengths)
        result['vendor_S11_S21_spectral_phase_increments']={k:v['phase_increment_delta_rad'] for k,v in comparisons.items()}
        result['vendor_S11_power'] = commercial['lumerical']['samples']['S11']['power']
    return measured, result


def mesh_pair(left, right):
    a, b = left['s'], right['s']
    if left['case_key'] != right['case_key'] or left['r'] >= right['r']:
        raise ValueError('Expected an increasing mesh pair with the same physics and material rule.')
    np.testing.assert_allclose(left['w'],right['w'],rtol=0,atol=1e-12)
    valid=left['valid'] & right['valid']
    power=abs(b[:,1])**2-abs(a[:,1])**2
    refl=abs(b[:,0]-a[:,0])
    # Apply the registered amplitude/temporal floor independently to both channels.
    eligible = valid[:,None] & left['phase_ok'] & right['phase_ok'] & (abs(a)>=.02) & (abs(b)>=.02)
    phase = np.angle(b*a.conj())
    qualified_phase=[[float(p) if ok else None for p,ok in zip(row, mask)]
                     for row,mask in zip(phase,eligible)]
    weak_ok=valid.copy()
    for measurement in (left,right):
        history=measurement['return_windows']
        if history is None:
            weak_ok[:] = False
        else:
            weak_ok &= np.array(history['qualification']['amplitude_qualified'],dtype=bool)
    return dict(meshes=[left['r'],right['r']], wavelength_um=right['w'].tolist(),
                power_delta_pp=(100*power).tolist(), power_pass=(valid & (abs(power)<=.01)).tolist(),
                S11_complex_difference=refl.tolist(), S11_time_eligible=weak_ok.tolist(),
                S11_difference_pass=[bool(d<=.005) if ok else None for d,ok in zip(refl,weak_ok)],
                S11_S21_phase_delta_rad=qualified_phase,
                S11_S21_phase_pass=[[bool(abs(p)<=.1) if p is not None else None for p in row]
                                    for row in qualified_phase])


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('receipts',type=Path,nargs='+')
    cli.add_argument('--cache',type=Path,default=ROOT/'datasets/calibration-arrays')
    cli.add_argument('--sfile',type=Path)
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    commercial_path=ROOT/'docs/verification/v012-grating-commercial-references.json'
    reference=json.loads(commercial_path.read_text())
    pairs=[]; cases=[]; previous={}
    for path in args.receipts:
        m,record=read(path,args.cache,args.sfile,reference)
        key=(m['vendor'],record['material'])
        if key in previous:
            pairs.append(dict(geometry=key[0],material=key[1],**mesh_pair(previous[key],m)))
        previous[key]=m
        cases.append(record)
    result=dict(protocol_sha256=sha(PROTOCOL),commercial_reference_sha256=sha(commercial_path),
                vendor_S_parameter_sha256=sha(args.sfile) if args.sfile else None,
                comparison='Positive-phase leads to common physical planes; relative spectral increments only for external Ansys phases. Tidy3D publishes guide power only. Null entries withhold unresolved phase or time histories.',
                cases=cases, mesh_pairs=pairs)
    with args.output.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__=='__main__':
    main()
