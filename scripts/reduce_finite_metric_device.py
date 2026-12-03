"""Compare an actual twenty-tooth rectilinear run against the published 3D Gaussian-to-guide power."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.calibrate_finite_grating import return_window_status, WL
from scripts.qualify_finite_metric import native_pair,sdk_basis,spectral,as_complex
from scripts.measure_finite_metric import ROOT,sha,array_sha


def reduce(directory,mesh):
    pair=native_pair(directory,'tidy3d',mesh,'gpu','run','mirror-y')
    mr,r=pair['reference'];md,d=pair['device'];basis,neff=sdk_basis(d)
    nominal=spectral(pair,basis)
    crops={f'{value:g} nm':spectral(pair,basis,value/1000) for value in (50,100)}
    weights=np.diff(r['upper_x_edges_um'])[:,None]*np.diff(r['upper_y_edges_um'])[None,:]
    h=r['upper'][-3:,...,0]
    norm=lambda v:np.sqrt(np.sum(abs(v.astype(np.complex128))**2*weights,axis=(2,3,4)))
    drift=np.max(norm(np.diff(h,axis=0))/norm(h[1:]),axis=0)
    gates=return_window_status(nominal['s11'],drift)
    pow_drift=np.max(abs(np.diff(nominal['power'][-3:],axis=0)),axis=0)
    s21_phase_drift=np.max(abs(np.angle(nominal['s21'][-2:]*nominal['s21'][-3:-1].conj())),axis=0)
    pout=nominal['power'][-1];s11=nominal['s11'][-1];s21=nominal['s21'][-1]
    power_crop=np.maximum.reduce([abs(v['power'][-1]-pout) for v in crops.values()])
    return_crop=np.maximum.reduce([abs(v['s11'][-1]-s11) for v in crops.values()])
    ref=ROOT/'docs/verification/v012-grating-commercial-references.json';sources=json.loads(ref.read_bytes())['tidy3d']
    vendor=np.interp(WL,sources['wavelength_um'],sources['coupling'])
    if not (mr['upper_z_colocated_um']==md['upper_z_colocated_um'] and abs(mr['upper_z_colocated_um']-.93)<1e-12):
        raise ValueError('The registered 0.93 µm physical measurement plane is missing.')
    decay_and_dft=bool(mr['duration']['qualified'] and md['duration']['qualified'])
    qualified=decay_and_dft&(power_crop<=.005)&(return_crop<=.001)&(pow_drift<=.003)&(drift<=.002)
    return dict(mesh_nm=mesh,scope='Finite twenty-tooth guide power, matched reference and output-fiber return. Local S21 phase uses a positive central Ey on the SDK strip basis and the registered source pulse origin.',
                wavelength_um=WL.tolist(),commercial_reference_sha256=sha(ref),tidy3d_power=vendor.tolist(),
                native_power=pout.tolist(),reference_window_reused_after_fs=mr['window_fs'][-1],signed_power_error_pp=(100*(pout-vendor)).tolist(),
                temporal_aperture_power_qualified=qualified.tolist(),matched_vendor_power_qualified=(qualified&(abs(pout-vendor)<=.02)).tolist(),
                spectrum=dict(s11=as_complex(s11),s21=as_complex(s21),return_history=as_complex(nominal['s11']),
                              guide_history=as_complex(nominal['s21']),weak_return_time=gates),
                max_last_two_guide_power_drift=pow_drift.tolist(),max_last_two_guide_phase_drift_rad=s21_phase_drift.tolist(),
                guide_time_phase_qualified=(qualified&(s21_phase_drift<=.05)&(abs(s21)>=.02)).tolist(),
                max_physical_crop_power_difference=power_crop.tolist(),max_physical_crop_s11_difference=return_crop.tolist(),
                receiver_neff=neff.tolist(),receiver_sha256=array_sha(basis),native={'reference':mr,'device':md},
                vendor_phase_and_return='Published straight 3D example provides guide power; external complex phase and return unavailable.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--mesh-nm',type=int,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--previous',type=Path)
    a=p.parse_args();r=reduce(a.data,a.mesh_nm)
    if a.previous:
        prev=json.loads(a.previous.read_bytes())
        if prev['mesh_nm']<=a.mesh_nm or prev['commercial_reference_sha256']!=r['commercial_reference_sha256']:
            raise ValueError('Previous result must use a coarser physical mesh and identical optical reference.')
        get=lambda obj,k:np.array(obj['spectrum'][k]['real'])+1j*np.array(obj['spectrum'][k]['imag'])
        p1,p2=np.array(prev['native_power']),np.array(r['native_power'])
        d11,d21=get(r,'s11'),get(r,'s21');o11,o21=get(prev,'s11'),get(prev,'s21')
        dp=p2-p1;dref=d11-o11;ph11=np.angle(d11*o11.conj());ph21=np.angle(d21*o21.conj())
        gate=np.array(prev['temporal_aperture_power_qualified'])&np.array(r['temporal_aperture_power_qualified'])
        return_phase_available=gate&(np.minimum(abs(d11),abs(o11))>=.02)&np.array(prev['spectrum']['weak_return_time']['phase_qualified'])&np.array(r['spectrum']['weak_return_time']['phase_qualified'])
        guide_phase_available=gate&np.array(prev['guide_time_phase_qualified'])&np.array(r['guide_time_phase_qualified'])
        r['mesh_comparison']=dict(previous_result_sha256=sha(a.previous),power_delta_pp=(100*dp).tolist(),return_complex_delta=as_complex(dref),
            guide_phase_delta_rad=ph21.tolist(),return_phase_delta_rad=ph11.tolist(),
            power_qualified=(gate&(abs(dp)<=.01)).tolist(),return_amplitude_qualified=(gate&(abs(dref)<=.005)).tolist(),
            return_phase_available=return_phase_available.tolist(),return_phase_qualified=(return_phase_available&(abs(ph11)<=.1)).tolist(),
            guide_phase_available=guide_phase_available.tolist(),guide_phase_qualified=(guide_phase_available&(abs(ph21)<=.1)).tolist())
    with a.output.open('x') as fp:
        json.dump(r,fp,indent=2,allow_nan=False);fp.write('\n')
