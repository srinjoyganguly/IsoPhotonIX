"""Compare saved optical fields with independent continuous circular-pupil quadrature and series."""
import argparse
import math
from pathlib import Path
import numpy as np
from qualify_fabricated_circuit import ROOT,load,save,sha

PROTOCOL=ROOT/'docs/verification/pupil-astigmatism-protocol.json'


def quadrature(coefficient,angle,xy,cfg):
    # u = rho² reduces the pupil's normalized radial area measure to du.
    nodes,weights=np.polynomial.legendre.leggauss(64)
    u=(nodes[:,None]+1)/2
    weights=weights/2
    phi=2*np.pi*np.arange(256)[None,:]/256
    radius=cfg['aperture_width_um']/2
    theta=np.deg2rad(angle)
    phase=2*np.pi*coefficient*np.sqrt(6)*u*np.cos(2*(phi-theta))
    phase-=2*np.pi*cfg['medium_index']*radius*np.sqrt(u)*(xy[0]*np.cos(phi)+xy[1]*np.sin(phi))/(cfg['wavelength_um']*cfg['focal_length_um'])
    return float(abs(weights@np.exp(1j*phase).mean(axis=1))**2)


def series(coefficient):
    a=2*np.pi*np.sqrt(6)*coefficient
    return float(sum((-a*a/4)**m/(math.factorial(m)**2*(2*m+1)) for m in range(24))**2)


def read(state,case,device):
    job=load(state/(case+'-'+device+'.json'))['job']
    d=state/'runs'/job
    return d,load(d/'config.json'),load(d/'metadata.json'),np.load(d/'arrays.npz')


def report(state,device,dest):
    cases=load(PROTOCOL)['campaign']
    if device=='gpu':cases=[case for case in cases if case[0]=='normal']
    records={};passes={};input_power={}
    for name,c,angle,n,pad in cases:
        folder,cfg,meta,a=read(state,name,device)
        m=meta['aberration'];quad=quadrature(c,angle,(0,0),cfg);analytic=series(c)
        independent_peak=quadrature(c,angle,m['sampled_focal_peak_xy_um'],cfg)
        dx,dy=meta['geometry_summary']['pitch_xy_um']
        input_power[name]=float(np.sum(abs(a['field_complex'][0])**2)*dx*dy)
        expected=bool(name!='underpadded')
        checks={'sampling_admission':m['qualified']==expected,'quadrature_vs_series':abs(quad-analytic)<=1e-10}
        if m['qualified']:
            checks.update(on_axis_continuum=abs(m['on_axis_strehl']-quad)<=.025,
                          peak_continuum=abs(m['peak_strehl']-independent_peak)<=.03)
        elif name=='underpadded':
            checks['failed_quality_withheld']=m['on_axis_strehl'] is None and m['peak_strehl'] is None and not all(m['checks'].values())
        if name=='weak':checks['weak_wavefront_limit']=abs(m['on_axis_strehl']-(1-(2*np.pi*c)**2))<=.005
        if name=='zero':
            from backend.scalar_wave_model import physical
            from backend.scalar_wave_solver import _solve
            cfg=dict(cfg);cfg.pop('aberration')
            base,_,_=_solve(cfg,physical(cfg),np)
            checks['legacy_arrays_bitwise']=all(np.array_equal(value,a[k]) for k,value in base.items())
            checks['unit_strehl']=m['on_axis_strehl']==m['peak_strehl']==1
        records[name]={'job':folder.name,'arrays_sha256':sha(folder/'arrays.npz'),'source_sha256':sha(folder/'implementation.zip'),
            'config_sha256':sha(folder/'config.json'),'actual_device':meta['actual_device'],'versions':meta['versions'],
            'coefficient_waves':c,'angle_deg':angle,'grid_per_axis':n,'padding':pad,'input_power':input_power[name],
            'timings':meta['timings'],'wall_seconds':meta['total_seconds'],'result':{k:v for k,v in m.items() if k!='ideal_focal_quality'},
            'direct_origin_intensity':quad,'analytic_origin_intensity':analytic,'direct_intensity_at_measured_peak':independent_peak,
            'absolute_on_axis_error':None if not m['qualified'] else abs(m['on_axis_strehl']-quad),
            'absolute_peak_error':None if not m['qualified'] else abs(m['peak_strehl']-independent_peak),'checks':checks}
        passes[name]=all(checks.values());a.close()
    comparisons={}
    if device=='cpu':
        nominal=records['normal']['result']
        for name in ('fine','expanded','rotated'):
            for metric in (('on_axis_strehl',) if name=='rotated' else ('on_axis_strehl','peak_strehl')):
                delta=abs(nominal[metric]-records[name]['result'][metric])
                comparisons[name+'_'+metric]={'absolute_difference':delta,'pass':delta<=.015}
        _,_,_,native=read(state,'normal',device);_,_,_,signed=read(state,'signed-equivalent',device)
        diff=np.linalg.norm(signed['field_complex']-native['field_complex'])/np.linalg.norm(native['field_complex'])
        comparisons['signed_quarter_turn']={'relative_complex_l2':float(diff),'pass':bool(diff<=1e-10)}
        native.close();signed.close()
        diff=max(abs(input_power['zero']-input_power[name])/input_power['zero'] for name,c,axis,n,pad in cases if n==192)
        comparisons['incident_power_at_matching_mesh']={'maximum_relative_difference':diff,'pass':diff<=1e-12}
    else:
        _,_,cm,ca=read(state,'normal','cpu');_,_,gm,ga=read(state,'normal','gpu')
        for k in ('field_complex','ideal_focal_field'):
            diff=float(abs(ca[k]-ga[k]).max());comparisons[k]={'maximum_absolute_difference':diff,'pass':diff<=1e-10}
        for k in ('phase_valid','plane_qualified','pupil_amplitude','aberration_opd_waves','x_um','y_um','distance_um'):
            comparisons[k]={'bitwise_equal':bool(np.array_equal(ca[k],ga[k])),'pass':bool(np.array_equal(ca[k],ga[k]))}
        for k in ('on_axis_strehl','peak_strehl'):
            diff=abs(cm['aberration'][k]-gm['aberration'][k]);comparisons[k]={'absolute_difference':diff,'pass':diff<=1e-10}
        ca.close();ga.close()
    status=all(passes.values()) and all(v['pass'] for v in comparisons.values())
    report={'schema':'isophotonix-primary-astigmatism-qualification','version':1,'device':device,'passed':status,
            'protocol_sha256':sha(PROTOCOL),'records':records,'case_passes':passes,'comparisons':comparisons}
    save(dest,report)
    print('Qualification:',status,passes,comparisons)
    if not status:raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state',required=True,type=Path)
    p.add_argument('--device',choices=['cpu','gpu'],required=True);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    report(a.state,a.device,a.output)
