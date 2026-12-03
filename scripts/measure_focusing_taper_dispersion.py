"""Blind nonlinear-taper prediction for the registered curved grating mesh pair."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.measure_finite_metric import sha
from scripts.measure_metric_taper_dispersion import C, local_beta, vertical_beta
from scripts.metric_focusing_setup import parameters


def phase(axes, dt_fs, model, wave_nm, span=1.45, axial=True):
    """Evaluate only the unetched taper/strip; exclude the radiation and fiber regions."""
    x, z = axes
    z = np.asarray(z)
    kz = 2 * np.sin(np.pi * C * dt_fs / (wave_nm / 1000)) / (C * dt_fs)
    # Ey is sampled on z edges. Use the actual native control-volume fractions inside the
    # Si core, then continue the oxide beyond the BOX and polished interface for this guide surrogate.
    lower = z[:-1] - np.r_[np.diff(z)[0], np.diff(z)[:-1]] / 2
    upper = (z[:-1] + z[1:]) / 2
    fraction = np.maximum(0., np.minimum(upper, model['height']) - np.maximum(lower, 0.)) / (upper-lower)
    eps = model['n_oxide']**2 + fraction * (model['n_si']**2-model['n_oxide']**2)
    # Extend the cladding at the actual exterior pitch to keep end effects measurable on both grids.
    slab_z = np.r_[z[0] - np.diff(z)[0] * np.arange(24,0,-1), z[:-1], z[-2] + np.diff(z)[-1]*np.arange(1,25)]
    slab_eps = np.r_[np.full(24, model['n_oxide']**2),eps,np.full(24,model['n_oxide']**2)]
    active=(slab_z>=-span)&(slab_z<=model['height']+span)
    n_core=vertical_beta(slab_z[active],slab_eps[active],kz)/kz
    radius, wide, narrow = model['radius'],model['width'],model['guide_width']
    taper_length=np.sqrt(radius**2-(wide/2)**2)
    lo=np.maximum(x[:-1],model['output_x'])
    hi=np.minimum(x[1:],taper_length-radius)
    hit=hi>lo
    ds=(hi-lo)[hit]; pitch=np.diff(x)[hit]; center=((lo+hi)/2)[hit]
    u=np.clip((center+radius)/taper_length,0,1)
    width=wide-(wide-narrow)*(1-u)**model['taper_exponent']
    kxy=np.array([local_beta(w,kz,n_core,model['n_oxide']) for w in width])
    if max(kxy*pitch/2)>=1:raise ValueError('No axial propagating root.')
    k_yee=2*np.arcsin(kxy*pitch/2)/pitch if axial else kxy
    return float(k_yee@ds),float(n_core),float(np.sum(ds))


def predict(folder):
    model=parameters('lumerical')
    waves=np.array([1500.,1525.,1550.,1575.,1600.])
    phases={};cases={}
    for nm in (40,20):
        base=folder/'full-focusing'/f'lumerical-mirror-y-{nm}nm-reference-run-gpu'
        p=base.with_suffix('.json');m=json.loads(p.read_bytes());a=base.with_suffix('.npz')
        if m['raw_sha256']!=sha(a):raise ValueError('The previously measured mesh archive differs.')
        with np.load(a) as d:
            axes=(d['edges_x_um'],d['edges_z_um'])
        dt=m['dt_seconds']*1.e15
        rows=[phase(axes,dt,model,w) for w in waves]
        phases[nm]=np.array([r[0] for r in rows])
        long_wall=[phase(axes,dt,model,w,span=2.)[0] for w in waves]
        zero=[phase(axes,dt,model,w,axial=False)[0] for w in waves]
        cases[str(nm)]=dict(reference_sha256=m['raw_sha256'],dt_fs=dt,phase_rad=phases[nm].tolist(),
            slab_index=[r[1] for r in rows],taper_plus_straight_length_um=rows[0][2],
            max_wall_sensitivity_rad=float(np.max(abs(phases[nm]-long_wall))),continuous_axial_phase_rad=zero)
    delta=phases[20]-phases[40]
    return dict(wavelength_nm=waves.tolist(),cases=cases,predicted_unwrapped_delta_rad=delta.tolist(),
        predicted_principal_delta_rad=np.angle(np.exp(1j*delta)).tolist(),
        preregistered_before_fine_device_spectrum=True,
        test='Compare only independently anchored channels. Require absolute wrapped residual <=0.35 rad in four bins and RMS less than half the zero-change predictor. Never apply the predicted phase to the native or external optical S data.',
        scope='Local effective-index guide uses actual staggered silicon thickness, mesh pitch, time step, filed nonlinear taper width and output position. Its oxide-clad slab excludes the substrate, source, first curved teeth, radiation, mode conversion and multiple reflections.')


def compare(prediction, spectrum):
    r=json.loads(spectrum.read_bytes());m=r['mesh_comparison']
    use=np.asarray(m['phase_available'],dtype=bool) if 'phase_available' in m else np.asarray(r['phase_anchor_qualified'],dtype=bool)
    actual=np.asarray(m['guide_phase_delta_rad'])
    predicted=np.asarray(prediction['predicted_principal_delta_rad'])
    residue=np.angle(np.exp(1j*(actual-predicted)))
    rms=lambda v:float(np.sqrt(np.mean(v[use]**2))) if use.any() else None
    n=int(np.sum((abs(residue)<=.35)&use))
    return dict(spectrum_sha256=sha(spectrum),phase_available=use.tolist(),signed_native_delta_rad=actual.tolist(),
        principal_residual_rad=residue.tolist(),within_035rad=n,rms_rad=rms(residue),zero_change_rms_rad=rms(actual),
        prediction_passed=bool(n>=4 and rms(residue)<.5*rms(actual)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--spectrum',type=Path)
    a=p.parse_args();j=predict(a.data)
    if a.spectrum is not None:j['measured_holdout']=compare(j,a.spectrum)
    a.output.write_text(json.dumps(j,indent=2,allow_nan=False)+'\n')
