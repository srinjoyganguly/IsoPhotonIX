"""Reintegrate native finite-grating E/H fields with registered receiver aperture crops."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from backend.dataset_catalog import required_report_bytes

from backend.adapters.fdtdx_ports3d_adapter import modal_amplitudes
from scripts.calibrate_finite_grating import normal_flux, return_window_status
from scripts.lumerical_grating3d import reflected_fiber_amplitude

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/'docs/verification/finite-fiber-registration-protocol.json'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def readout(report, archive, trim, axis):
    dx = 1 / report['settings']['resolution']
    sy = slice(trim, -trim) if trim and axis == 'y' else slice(None)
    sz = slice(trim, -trim) if trim and axis == 'z' else slice(None)
    sx = slice(trim, -trim) if trim and axis == 'x' else slice(None)
    native = archive['dev_output'][:, :, 0, sy, sz]
    e = archive['dev_mode_e'][:, :, sy, sz]
    h = archive['dev_mode_h'][:, :, sy, sz]
    # Keep the same restricted electromagnetic fields and renormalize the surviving mode.
    amplitude, mode_power = modal_amplitudes(native, e, h, dx**2)
    net_out = -.5*dx**2*np.real(native[:, 1]*native[:, 5].conj()
                                - native[:, 2]*native[:, 4].conj()).sum(axis=(1,2), dtype=np.float64)
    inc = archive['ref_upper'][:, :, sx, sy]
    dut = archive['dev_upper'][:, :, sx, sy]
    incident = -normal_flux(inc, dx)
    if not np.isfinite(incident).all() or np.any(incident <= 0):
        raise ValueError('Incident illumination has nonpositive flux in the measured aperture.')
    returned = reflected_fiber_amplitude(dut-inc, inc, incident, dx)
    return amplitude[:,1], mode_power, net_out, incident, returned


def evaluate(path, cache):
    body = required_report_bytes(path)
    report = json.loads(body)
    if report['case_id'] != 'finite-grating-3d' or report['actual_device']!='cuda:0':
        raise ValueError('Require a native finite-width NVIDIA grating.')
    ref = report['stages']['reference']
    dev = report['stages']['device']
    if any(ref[k]!=dev[k] for k in ('source_eh_sha256','source_time_offsets_sha256','device_name','actual_device')):
        raise ValueError('Reference and device have different source fields, delays or hardware.')
    original = path.parent/report.get('arrays_file','arrays.npz')
    if not original.is_file():
        original = cache/(report['arrays_sha256']+'.npz')
    if sha(original)!=report['arrays_sha256']:
        raise ValueError('Native electromagnetic archive digest mismatch.')
    with np.load(original, allow_pickle=False) as data:
        # Load once: repeated access to an NpzFile would inflate the upper planes on every crop.
        keys = ['dev_output','dev_mode_e','dev_mode_h','ref_upper','dev_upper','coupling',
                'output_mode','ref_wavelength_um','dev_wavelength_um','incident_power']
        fields = {k:data[k] for k in keys}
        np.testing.assert_array_equal(fields['ref_wavelength_um'], fields['dev_wavelength_um'])
        measured, norm, flux, inc, returned = readout(report,fields,0,'y')
        power = abs(measured)**2/inc
        np.testing.assert_allclose(measured, fields['output_mode'], rtol=2e-6, atol=1e-10)
        np.testing.assert_allclose(power, fields['coupling'], rtol=0, atol=1e-5)
        np.testing.assert_allclose(inc, fields['incident_power'], rtol=2e-6, atol=0)
        settled = None
        if 'dev_reciprocal_return_history' in data:
            hist = data['dev_reciprocal_return_history']
            ref_error = np.max([v['relative_incident_plane_l2_change'] for v in ref['history'][-2:]],axis=0)
            settled = return_window_status(hist, ref_error)
            np.testing.assert_allclose(hist[-1], returned, rtol=4e-6, atol=1e-7)
        crops=[]
        for trim in (1,2):
            for axis in ('x','y','z'):
                amp, mode_norm, cropped_flux, cropped_inc, refl = readout(report,fields,trim,axis)
                # Vary receiver and illumination readouts independently, including for y trims.
                guide_delta = abs(amp)**2/inc-power
                incident_delta = abs(measured)**2/cropped_inc-power
                return_delta = abs(refl-returned)
                crops.append(dict(axis=axis, cells_each_edge=trim, trim_um=trim/report['settings']['resolution'],
                                  guide_power_change=guide_delta.tolist(), illumination_power_change=incident_delta.tolist(),
                                  excluded_guide_flux_over_incident=((flux-cropped_flux)/inc).tolist(),
                                  retained_mode_flux_fraction=(mode_norm/norm).tolist(),
                                  retained_incident_fraction=(cropped_inc/inc).tolist(),
                                  return_absolute_change=return_delta.tolist(),
                                  aperture_pass=((abs(guide_delta)<=.005)&(abs(incident_delta)<=.005)&(return_delta<=.001)).tolist()))
    return dict(receipt_sha256=hashlib.sha256(body).hexdigest(), arrays_sha256=sha(original), geometry=report['settings']['geometry'],
                cells_per_um=report['settings']['resolution'], material=report['settings'].get('grating_material_model','volume-average'),
                wavelength_um=fields['ref_wavelength_um'].tolist(), power=power.tolist(), return_power=(abs(returned)**2).tolist(),
                strict_all_crops_pass=np.all([r['aperture_pass'] for r in crops],axis=0).tolist(),
                weak_return_time_checks=settled, crops=crops)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipts', type=Path, nargs='+')
    parser.add_argument('--cache', type=Path, default=ROOT/'datasets/calibration-arrays')
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    result={'protocol_sha256':sha(PROTOCOL), 'scope':'Finite native output and upper illumination readouts cropped on their original grid. Cropping may reveal clipped flux but cannot measure fields beyond the stored aperture.', 'cases':[evaluate(p,args.cache) for p in args.receipts]}
    with args.output.open('x') as stream:
        json.dump(result, stream, separators=(',',':'), allow_nan=False)
        stream.write('\n')
    for r in result['cases']:
        print(r['geometry'],r['cells_per_um'],r['strict_all_crops_pass'])
