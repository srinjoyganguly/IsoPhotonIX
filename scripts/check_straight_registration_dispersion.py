"""Compare analytical longitudinal Yee dispersion with actual straight-guide propagation."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.calibrate_layout_ports3d import frame
from scripts.calibrate_loaded_ring3d import LIGHT, fingerprint
from scripts.curved_ring_coupler import file_sha, tempfile_file
from scripts.straight_registration import configuration, straight_inverse

PROTOCOL='docs/verification/straight-registration-dispersion-protocol.json'


def effective_frequency(wavelength_um, dt):
    if min(wavelength_um,dt)<=0 or not np.isfinite([wavelength_um,dt]).all():
        raise ValueError('Expected finite positive wavelength and measured time step.')
    frequency=LIGHT/(wavelength_um*1e-6)
    if frequency*dt>=.5:
        raise ValueError('The physical frequency lies outside the native time Nyquist interval.')
    return frequency*np.sinc(frequency*dt)


def discrete_index(wavelength_um, dx_um, frequency_h, mode_index):
    k_h=2*np.pi*frequency_h/LIGHT*1e-6*mode_index
    q=dx_um*k_h/2
    if not 0<q<1 or not np.isfinite(q):
        raise ValueError('The predicted propagation is outside the real first Brillouin zone.')
    return float(wavelength_um*np.arcsin(q)/(np.pi*dx_um))


def plane_for_case(row):
    config=configuration(row['vendor'],row['mesh'],row['axis'],row['offset_cells'])
    geo=config['geometry']; axis=geo['axis']
    shape=list(geo['shape']);shape[axis]=1
    native=straight_inverse(dict(geo,shape=shape),config['role'])
    aperture=config['ports'][0]
    start=list(aperture['start']);start[axis]=0
    cut=tuple(slice(i,i+n) for i,n in zip(start,aperture['size']))
    plane=frame(native[(np.array([0,4,8]),*cut)],axis)
    if fingerprint(plane)!=row['plane_material_sha256']:
        raise ValueError('The recomputed transverse tensor differs from the native GPU monitor material.')
    return plane


def check(report):
    import jax
    import jax.numpy as jnp
    from fdtdx.core.physics.modes import compute_mode

    target=jax.devices('cpu')[0]
    if jax.default_backend()!='cpu':
        raise RuntimeError('Run the transverse diagnostic with JAX_PLATFORMS=cpu.')
    modes={}; rows=[]
    for case in report['cases']:
        plane=plane_for_case(case);dx=1/case['mesh'];dt=case['timing']['dt_seconds']
        def mode(frequency):
            key=(case['plane_material_sha256'],dx,frequency)
            if key not in modes:
                _,_,n=compute_mode(frequency=frequency,inv_permittivities=jax.device_put(plane,target),
                    inv_permeabilities=1.,resolution=dx*1e-6,direction='+',mode_index=0,
                    filter_pol='te',dtype=jnp.float32)
                v=complex(np.asarray(n))
                if not 1.<v.real<3.5 or abs(v.imag)>1e-5 or not np.isfinite(v):
                    raise ValueError('Expected a guided lossless transverse mode.')
                modes[key]=v.real
            return modes[key]
        observations=[]
        for measured in case['observations']:
            w=measured['wavelength_um']; physical=LIGHT/(w*1e-6); shifted=effective_frequency(w,dt)
            n=mode(physical); nh=mode(shifted)
            if abs(n-measured['native_mode_prior_n_eff'])>5e-5:
                raise ValueError('CPU transverse calculation does not recover the measured native-mode prior.')
            predicted=discrete_index(w,dx,shifted,nh)
            length=case['half_ring_length_um']; k0=2*np.pi/w
            nominal_error=(n-measured['n_eff'])*k0*length
            predicted_error=(predicted-measured['n_eff'])*k0*length
            observations.append(dict(wavelength_um=w,shifted_wavelength_um=LIGHT/shifted*1e6,
                    native_mode_at_physical_frequency=n,native_mode_at_shifted_frequency=nh,
                    fdtd_index=measured['n_eff'],predicted_index=predicted,
                    nominal_half_ring_phase_error_rad=nominal_error,
                    corrected_half_ring_phase_error_rad=predicted_error,qualified=measured['qualified'],
                    status='inconclusive' if not measured['qualified'] else ('pass' if abs(predicted_error)<=.10 else 'fail')))
        rows.append(dict(name=case['name'],observations=observations))
    eligible=[o for row in rows for o in row['observations'] if o['qualified']]
    summary={}
    for name in ('nominal','corrected'):
        residual=np.array([o[name+'_half_ring_phase_error_rad'] for o in eligible])
        summary[name]=dict(rms_rad=float(np.sqrt(np.mean(residual**2))) if residual.size else None,
                   max_absolute_rad=float(np.max(abs(residual))) if residual.size else None,
                   below_0_10_rad=int(np.sum(abs(residual)<=.10)))
    return dict(schema=1,protocol_sha256=file_sha(Path(PROTOCOL)),qualified_observations=len(eligible),
                frequency_solves=len(modes),placement=str(target),summary=summary,cases=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-report',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=check(json.loads(args.gpu_report.read_bytes()))
    result['gpu_report_sha256']=file_sha(args.gpu_report)
    with tempfile_file(args.output,'w') as stream:
        json.dump(result,stream,separators=(',',':'),allow_nan=False)
        stream.write('\n')
