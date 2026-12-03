"""Cross-check real compact Meep fields against the local Tidy3D receiver and measured FDTDX reference."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from backend.adapters.fdtdx_ports3d_adapter import modal_amplitudes
from scripts.audit_metric_grating_source import overlaps
from scripts.compare_grating_tidy_receiver import receiver
from scripts.measure_metric_compact_meep import WAVE, flux_below, sha
from scripts.metric_gaussian_phase import anchor


def gauge(expr):
    return dict(real=expr.real.tolist(),imag=expr.imag.tolist())


def measured(directory,res,role):
    meta=directory/f'meep-compact-r{res}-{role}.json'
    row=json.loads(meta.read_bytes());data=meta.with_suffix('.npz')
    if row['raw_sha256']!=sha(data) or row['role']!=role or row['mesh_cells_um']!=res:
        raise ValueError('Unidentified native Meep acquisition.')
    native=np.load(data,allow_pickle=False)
    np.testing.assert_equal(native['wavelength_um'],WAVE)
    return row,native


def check_source(s):
    import tidy3d as td
    x,y=s['upper_x'],s['upper_y']
    weights=s['upper_weight']
    z=float(s['upper_z'][0])
    if abs(z-.93)>1e-7:raise ValueError('Unmatched physical upper plane.')
    def analytic(angle):
        source=td.GaussianBeamProfile(center=(1.8,0,1.18),size=(6,6,0),freqs=td.C_0/WAVE,
                                      angle_theta=np.deg2rad(angle),pol_angle=np.pi/2,direction='-',waist_radius=1.5)
        return [source.analytic_beam(x=x-1.8,y=y,z=np.array([z-1.18]),background_n=np.ones(len(WAVE),complex),
                         field=c)[:,:,:,0,:].transpose(3,0,1,2) for c in ('E','H')]
    f=s['upper'][-1]
    fits={str(angle):overlaps(f,*analytic(angle),weights) for angle in (14.5,0.,-14.5)}
    ratio=flux_below(f,weights)/s['native_flux'][-1]
    return dict(registered_tilt_eh_overlap=fits['14.5'],normal_negative=fits['0.0'],opposite_tilt_negative=fits['-14.5'],
                half_real_colocated_flux_to_native_flux=ratio.tolist(),upper_z_um=z,
                upper_cubature_um2=float(weights.sum()),upper_x_samples=[float(x[0]),float(x[-1])],upper_y_samples=[float(y[0]),float(y[-1])])


def cross_method_launch(meep,fdtdx_dir,gold):
    """Compare independently emitted signed E/H fields over their shared physical aperture."""
    from scripts.qualify_finite_metric import widths
    path=fdtdx_dir/'compact-mirror-y-40nm-reference-settling-cpu.npz'
    if sha(path)!=gold['role']['reference']['raw_sha256']:
        raise ValueError('The independent FDTDX source field differs from the registered measurement.')
    with np.load(path,allow_pickle=False) as native:
        x,y=native['upper_x_edges_um'],native['upper_y_edges_um']
        fw=widths(x,True)[:,None]*widths(y,True)[None,:]
        mx,my=meep['upper_x'],meep['upper_y']
        mask_x=(x[:-1]>=mx[0])&(x[:-1]<=mx[-1]);mask_y=(y[:-1]>=my[0])&(y[:-1]<=my[-1])
        xx,yy=np.meshgrid(x[:-1][mask_x],y[:-1][mask_y],indexing='ij')
        weight=fw[mask_x][:,mask_y]
        full=native['upper'][-1,...,0]
        fine_anchor=anchor(full,x[:-1],y[:-1],WAVE,1.8,.04)
        coarse_anchor=anchor(full,x[:-1],y[:-1],WAVE,1.8,.08)
        f=full[:,:,mask_x][:,:,:,mask_y]
        measured=RegularGridInterpolator((mx,my),meep['upper'][-1].transpose(2,3,0,1),bounds_error=True)((xx,yy)).transpose(2,3,0,1)
    fit=overlaps(measured,f[:,:3],f[:,3:],weight)
    signed={}
    for name,degree in (('s11',2),('s21',1)):
        value=np.asarray(gold[name]['real'])+1j*np.asarray(gold[name]['imag'])
        signed[name]=gauge(value/fine_anchor**degree)
    return dict(squared_field_overlaps=fit,fdtdx_common_signed=signed,anchor_delta_rad=np.angle(fine_anchor*coarse_anchor.conj()).tolist(),used_physical_area_um2=float(weight.sum()),
                registered_area_covered=float(weight.sum()/fw.sum()),fdtdx_source_sha256=sha(path))


def native_receiver(path,md,meep,basis,pin,sdk_power,native_power):
    """Reproject one field with both receivers and one common electromagnetic quadrature."""
    with np.load(path,allow_pickle=False) as modes:
        if str(modes['device_sha256'])!=md['raw_sha256']:
            raise ValueError('The native MPB profile belongs to a different Maxwell grid.')
        np.testing.assert_equal(modes['weight'],meep['port_weight'])
        np.testing.assert_equal(modes['wavelength_um'],WAVE)
        e,h=np.split(modes['fields'],2,axis=1)
        fit=overlaps(modes['fields'],*basis,modes['weight'])
        weight=np.sqrt(modes['weight']);fields=meep['output'][-1]
        waves,p0=modal_amplitudes(fields*weight,e*weight,h*weight,1.)
        np.testing.assert_allclose(p0,1.,atol=1e-12)
        power=abs(waves[:,1])**2/pin
        flux=-.5*np.sum(np.real(fields[:,1]*fields[:,5].conj()-fields[:,2]*fields[:,4].conj())*modes['weight'],axis=(1,2))/pin
        return dict(mode_profile_sha256=sha(path),native_effective_index=modes['effective_index'].tolist(),
                    native_group_velocity_over_c=modes['group_velocity'].tolist(),native_edge_ey_fraction=modes['edge_ey_power_fraction'].tolist(),
                    sdk_to_mpb_vector_mode_overlap=fit,same_field_mpb_projection_power=power.tolist(),
                    sdk_minus_mpb_same_quadrature_pp=(100*(sdk_power-power)).tolist(),
                    same_mode_direct_minus_native_monitor_pp=(100*(power-native_power)).tolist(),centered_plane_net_forward_toward_output=flux.tolist(),
                    scope='Both local modal bases are integrated against the same six recorded Meep field components and incident normalization. The native mode-monitor amplitude additionally uses Meep native staggered fields and its flux normalization; this comparison cannot separate their individual contributions. Total aperture flux can include radiation and near fields.')


def measure(directory,res,modes,neff,fdtdx,fdtdx_dir):
    import tidy3d as td
    mr,s=measured(directory,res,'reference');md,d=measured(directory,res,'device')
    if md['reference_sha256']!=mr['raw_sha256'] or mr['worker_sha256']!=md['worker_sha256']:
        raise ValueError('The incident and device do not share an acquisition operator.')
    launch=check_source(s)
    launch['independent_meep_to_fdtdx_fields']=cross_method_launch(s,fdtdx_dir,fdtdx)
    y,z=d['port_y'],d['port_z'];p=np.sqrt(d['port_weight'])
    yy,zz=np.meshgrid(y,z,indexing='ij')
    if abs(float(d['port_x'][0])+3.465)>1e-7:raise ValueError('Unmatched physical guided plane.')
    basis=np.zeros((2,len(WAVE),3,*p.shape),complex)
    for i,w in enumerate(WAVE):
        for kind,letter in enumerate(('E','H')):
            for j,ax in enumerate('xyz'):
                v=getattr(modes,letter+ax).sel(f=td.C_0/w,method='nearest').isel(mode_index=0).squeeze().transpose('y','z')
                basis[kind,i,j]=RegularGridInterpolator((v.y,v.z),v.values,bounds_error=False,fill_value=0)((yy,zz))*(td.ETA_0 if kind else 1.)
        central=basis[0,i,1,np.argmin(abs(y)),np.argmin(abs(z-.13))]
        basis[:,i]*=np.exp(-1j*np.angle(central))
    guided,_=modal_amplitudes(d['output'][-1]*p,*(basis*p),1.)
    pin=flux_below(s['upper'][-1],s['upper_weight'])
    if np.any(pin<=0):raise ValueError('Downward measured power is required.')
    phase=anchor(s['upper'][-1],s['upper_x'],s['upper_y'],WAVE,1.8,.04)
    coarser=anchor(s['upper'][-1],s['upper_x'],s['upper_y'],WAVE,1.8,.08)
    s21=(guided[:,1]/np.sqrt(pin))/phase
    ps=abs(s21)**2;pn=d['power'][-1]
    backward=abs(d['alpha'][-1,:,1])**2;forward=abs(d['alpha'][-1,:,0])**2
    gold=np.asarray(fdtdx['guide_power']);differences=pn-gold
    # Qualify a directed source only when both E and H discriminate its intended signed tilt.
    ok=np.ones(len(WAVE),bool)
    for k in ('electric','magnetic'):
        v=np.asarray(launch['registered_tilt_eh_overlap'][k]);neg=np.maximum(launch['normal_negative'][k],launch['opposite_tilt_negative'][k])
        ok &= (v>neg)&(v>.9)
    direction=forward<backward
    elapsed=np.asarray(d['time_fs'][-3:])
    norm_s11=d['s11'][-1]/phase**2
    m11=np.max(abs(np.diff(d['s11'][-3:],axis=0)),axis=0)
    hist11=d['s11'][-3:]/phase**2
    hist21=np.asarray([modal_amplitudes(f*p,*(basis*p),1.)[0][:,1]/np.sqrt(pin)/phase for f in d['output'][-3:]])
    phase_res={}
    for name,history in (('s11',hist11),('s21',hist21)):
        previous=launch['independent_meep_to_fdtdx_fields']['fdtdx_common_signed'][name]
        fixed=np.asarray(previous['real'])+1j*np.asarray(previous['imag'])
        phase_res[name]=dict(max_last_two_time_drift_rad=np.max(abs(np.angle(history[1:]*history[:-1].conj())),axis=0).tolist(),
                             minimum_time_window_amplitude=np.min(abs(history),axis=0).tolist(),
                             meep_minus_fdtdx_rad=np.angle(history[-1]*fixed.conj()).tolist(),complex_delta=gauge(history[-1]-fixed))
    m21=np.max(abs(np.diff(d['power'][-3:],axis=0)),axis=0)
    min_flux=np.max(abs(np.diff(s['native_flux'][-3:],axis=0))/s['native_flux'][-1],axis=0)
    time_gate=(min_flux<=.002)&(m21<=.003)&(m11<=.001)
    same_mode=native_receiver(directory/f'meep-compact-r{res}-native-mode.npz',md,d,basis,pin,ps,pn)
    return dict(common_signed_phase_diagnostics=phase_res,independent_receiver_control=same_mode,mesh_cells_per_um=res,roles={'reference':mr,'device':md},native_mpb_guide_power=pn.tolist(),local_tidy_receiver_power=ps.tolist(),
               local_tidy_receiver_minus_native_pp=(100*(ps-pn)).tolist(),native_forward_to_backward_guide_power=(forward/backward).tolist(),
               native_mpb_minus_fdtdx_pp=(100*differences).tolist(),common_tidy_receiver_minus_fdtdx_pp=(100*(ps-gold)).tolist(),
               matched_meep_fdtdx_mpb_power_qualified=(ok&direction&time_gate&(abs(differences)<=.02)).tolist(),
               guide_direction_qualified=direction.tolist(),registered_source_qualified=ok.tolist(),source_shape=launch,
               guide_x_um=float(d['port_x'][0]),guide_y_samples=[float(y[0]),float(y[-1])],guide_z_samples=[float(z[0]),float(z[-1])],
               guide_area_um2=float(np.sum(p**2)),sdk_neff=neff.tolist(),sdk_s21_common_phase=gauge(s21),reciprocal_s11_common_phase=gauge(norm_s11),
               phase_anchor_40_minus_80_rad=np.angle(phase*coarser.conj()).tolist(),last_three_device_fs=elapsed.tolist(),
               last_two_max_native_power_drift=m21.tolist(),last_two_max_s11_drift=m11.tolist(),last_two_max_incident_flux_relative_drift=min_flux.tolist(),
               time_qualified=time_gate.tolist(),source_convention='Native Meep complex-point Gaussian fixed at the nominal carrier and driven by its Gaussian time source. FDTDX uses independently normalized projected waist samples and frequency-dependent propagation delays. Matched full physical incident references supply each normalization.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--fdtdx-native',type=Path,required=True);p.add_argument('--resolutions',nargs='+',type=int,choices=(18,24),default=[18,24]);a=p.parse_args()
    original=Path('docs/verification/finite-fiber-metric-portable.json')
    fdtdx=json.loads(original.read_bytes());modes,neff=receiver();cases=[measure(a.data,r,modes,neff,fdtdx,a.fdtdx_native) for r in a.resolutions]
    record=dict(scope='Independent finite eight-tooth compact grating. Two local 3D Maxwell engines with separate physical incident fields and independent native modal receivers.',wavelength_um=WAVE.tolist(),fdtdx_receipt_sha256=sha(original),
                fdtdx_guide_power=fdtdx['guide_power'],cases=cases)
    if a.resolutions==[18,24]:
        coarse,fine=cases
        residual=np.asarray(fine['native_mpb_guide_power'])-coarse['native_mpb_guide_power']
        ok=np.asarray(fine['registered_source_qualified'])&coarse['registered_source_qualified']&fine['time_qualified']&coarse['time_qualified']&fine['guide_direction_qualified']&coarse['guide_direction_qualified']
        record['meep_18_to_24']={'power_delta_pp':(100*residual).tolist(),'power_qualified':(ok&(abs(residual)<=.01)).tolist()}
        for component,key in (('s11','reciprocal_s11_common_phase'),('s21','sdk_s21_common_phase')):
            def phasor(case):
                a=case[key];return np.asarray(a['real'])+1j*np.asarray(a['imag'])
            before,after=phasor(coarse),phasor(fine);phase_change=np.angle(after*before.conj())
            eligible=ok.copy()
            for result in (coarse,fine):
                phase=result['common_signed_phase_diagnostics'][component]
                eligible&=(np.asarray(phase['max_last_two_time_drift_rad'])<=.05)&(np.asarray(phase['minimum_time_window_amplitude'])>=.02)
                eligible&=abs(np.asarray(result['phase_anchor_40_minus_80_rad']))<=.01
            record['meep_18_to_24'][component]=dict(complex_delta=gauge(after-before),phase_delta_rad=phase_change.tolist(),
                phase_available=eligible.tolist(),within_registered_component_phase_tolerance=(eligible&(abs(phase_change)<=.10)).tolist())
            if component=='s11':
                record['meep_18_to_24'][component]['within_component_return_amplitude_tolerance']=(ok&(abs(after-before)<=.005)).tolist()
    with a.output.open('x') as fp:json.dump(record,fp,indent=2,allow_nan=False);fp.write('\n')
