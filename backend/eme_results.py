"""Acquire, certify and present finite-wall modal scattering from both incident ports."""
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import time

import numpy as np

from .archive_io import open_artifact
from .eme_engine import solve_wavelength, section_fields, UnresolvedMode, Basis
from .eme_project import physical


KEYS=('s','all_channel_power','outgoing_electric_amplitudes','beta','open_count','interface_relative_jump',
      'condition','reciprocity','all_channel_power_error')
LIMITS={'interface_relative_jump':.025,'matrix_condition':1e9,'fundamental_reciprocity':1e-8,
        'all_channel_power_error':1e-7,'phase_power':.001,'absolute_beta_over_k0':1e-5}


def acquire(cfg,output):
    spec=physical(cfg);K=cfg['mode_count'];sections=len(spec['sections']);w=np.array(cfg['wavelength_um']);nw=len(w)
    shapes={'s':(2,2),'all_channel_power':(2,K,2),'outgoing_electric_amplitudes':(2,K,2),'beta':(sections,K),
            'open_count':(sections,),'interface_relative_jump':(sections-1,2,2),'condition':(),'reciprocity':(),'all_channel_power_error':(2,)}
    a={key:np.full((nw,*shape),np.nan,dtype=complex if key in ('s','outgoing_electric_amplitudes','beta') else float) for key,shape in shapes.items()}
    computed=np.zeros(nw,bool);valid=np.zeros(nw,bool);reasons=[];seconds=[];field_keys=[]
    for j,wave in enumerate(w):
        start=time.perf_counter()
        try:row=solve_wavelength(spec,wave,field=j==cfg['field_wavelength_index'])
        except (UnresolvedMode,np.linalg.LinAlgError) as exc:
            reasons.append([str(exc)])
        else:
            for key in KEYS:a[key][j]=row[key]
            computed[j]=True;valid[j]=not row['reasons'];reasons.append(row['reasons'])
            if 'field' in row:
                field_keys=list(row['field'])
                a.update(row['field'])
        seconds.append(time.perf_counter()-start)
    a.update(wavelength_um=w,computed_bin=computed,valid_bin=valid,phase_valid=valid[:,None,None] & (abs(a['s'])**2>LIMITS['phase_power']))
    output=Path(output)
    np.savez_compressed(output/'arrays.npz',**a)
    with (output/'arrays.npz').open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(solver='eigenmode-expansion',device='cpu',actual_device='CPU / NumPy finite-wall TE mode matching',
                device_name='CPU / NumPy LAPACK',precision='complex128',array_sha256=sha,versions={'numpy':version('numpy')},
                geometry_summary=spec,reasons=reasons,limits=LIMITS,field_keys=field_keys,field_component='Ez',
                source={'type':'Fundamental positive-Ez port mode from each side, separately','normalization':'unit power for each input'},
                boundaries={'y':'physical Dirichlet PEC walls','x':'outgoing leads at the two actual reference planes','z':'invariant'},
                reference_planes_x_um=[cfg['left_plane_x_um'],cfg['right_plane_x_um']],sign_convention='exp(-iωt), positive-x propagation exp(+iβx).',
                field_units='Ez in unit-input modal units; H fields multiplied by the vacuum impedance.',
                timings={'per_frequency_cpu_s':seconds,'total_cpu_wall_s':sum(seconds)})


def close(a,b,message,*,atol=1e-10,rtol=1e-10):
    if np.shape(a)!=np.shape(b) or not np.allclose(a,b,atol=atol,rtol=rtol):
        raise ValueError(message)


def positive_eigenvalue_count(epsilon,k0,dy):
    """Independent Sturm sequence for the number of positive transverse beta-squared roots."""
    off_squared=1/dy**4
    diagonal=k0*k0*epsilon-2/dy**2
    tiny=np.finfo(float).eps*max(1.,np.max(np.abs(diagonal)))
    pivot=float(diagonal[0])
    count=int(pivot>0)
    for entry in diagonal[1:]:
        if abs(pivot)<tiny:pivot=-tiny
        pivot=float(entry)-off_squared/pivot
        count+=int(pivot>0)
    return count


def physical_profiles(spec):
    n=spec['transverse_cells'];dy=spec['span_y_um']/n
    y=np.linspace(-spec['span_y_um']/2,spec['span_y_um']/2,n+1)[1:-1]
    eps=[]
    for section in spec['sections']:
        c=section['center_y_um'];a=section['width_um']/2
        fraction=np.clip((np.minimum(y+dy/2,c+a)-np.maximum(y-dy/2,c-a))/dy,0,1)
        eps.append(spec['cladding_index']**2+fraction*(section['index']**2-spec['cladding_index']**2))
    return eps,dy


def read_arrays(directory,cfg,meta):
    spec=physical(cfg);N=len(cfg['wavelength_um']);K=cfg['mode_count'];M=len(spec['sections'])
    if meta.get('solver')!='eigenmode-expansion' or meta.get('device')!='cpu' or meta.get('limits')!=LIMITS or meta.get('geometry_summary')!=spec:
        raise ValueError('Saved modal geometry, execution target or qualification thresholds changed.')
    with open_artifact(Path(directory)/'arrays.npz') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=meta['array_sha256']:raise ValueError('Native modal archive digest mismatch.')
        stream.seek(0)
        with np.load(stream,allow_pickle=False) as raw:a={name:raw[name] for name in raw.files}
    if not np.array_equal(a['wavelength_um'],cfg['wavelength_um']):raise ValueError('Saved mode wavelengths differ from the requested spectrum.')
    for name,shape in [('computed_bin',(N,)),('valid_bin',(N,)),('phase_valid',(N,2,2))]:
        if a[name].dtype!=np.bool_ or a[name].shape!=shape:raise ValueError('Mode eligibility masks must have their native Boolean shape.')
    for name,shape in [('s',(N,2,2)),('beta',(N,M,K)),('interface_relative_jump',(N,M-1,2,2)),('open_count',(N,M)),
                       ('outgoing_electric_amplitudes',(N,2,K,2)),('all_channel_power',(N,2,K,2)),
                       ('all_channel_power_error',(N,2)),('reciprocity',(N,)),('condition',(N,))]:
        if a[name].shape!=shape or not np.isfinite(a[name][a['computed_bin']]).all() or not np.isnan(a[name][~a['computed_bin']]).all():
            raise ValueError('Computed and unresolved modal rows must preserve matching shapes and finite data: '+name)
    profiles,dy=physical_profiles(spec)
    for name in ('s','beta','outgoing_electric_amplitudes'):
        if a[name].dtype!=np.complex128:raise ValueError('Complex modal coefficients must preserve both phasor components.')
    for j,w in enumerate(a['wavelength_um']):
        if bool(a['valid_bin'][j])==bool(meta['reasons'][j]):raise ValueError('Stored mode-matching qualification conflicts with its diagnostic reasons.')
        if not a['computed_bin'][j]:
            if a['valid_bin'][j]:raise ValueError('Uncomputed mode-matching bins cannot be qualified.')
            continue
        beta=a['beta'][j];out=a['outgoing_electric_amplitudes'][j];k0=2*np.pi/w
        open_count=np.array([positive_eigenvalue_count(eps,k0,dy) for eps in profiles])
        if not np.array_equal(open_count,a['open_count'][j]):
            raise ValueError('Reported number of propagating modes disagrees with an independent Sturm count.')
        if np.any(np.diff((beta**2).real,axis=1)>1e-9):
            raise ValueError('Retained propagation constants are not in descending physical order.')
        if np.min(beta.real)<0 or np.min(beta.imag)<0:raise ValueError('A propagation branch grows away from a junction.')
        weights=np.sqrt(np.maximum(beta[[0,-1]].real,0)/(2*k0))
        directional=out*weights[:,:,None];power=abs(directional)**2;s=directional[:,0,:]
        close(s,a['s'][j],'Signed fundamental coefficients disagree with modal flux normalization.')
        close(power,a['all_channel_power'][j],'Open-channel power differs from the emitted modal coefficients.')
        close(abs(power.sum(axis=(0,1))-1),a['all_channel_power_error'][j],'Power balance changed.')
        close(abs(s[0,1]-s[1,0]),a['reciprocity'][j],'Fundamental reciprocity check changed.')
        ok=(np.all(a['open_count'][j]<=K) and np.max(a['interface_relative_jump'][j],initial=0)<=LIMITS['interface_relative_jump'] and
            a['condition'][j]<=LIMITS['matrix_condition'] and a['reciprocity'][j]<=LIMITS['fundamental_reciprocity'] and
            np.max(a['all_channel_power_error'][j])<=LIMITS['all_channel_power_error'])
        if ok!=a['valid_bin'][j]:raise ValueError('Stored modal field or flux diagnostics disagree with eligibility.')
    expected=a['valid_bin'][:,None,None] & (np.abs(a['s'])**2>LIMITS['phase_power'])
    if not np.array_equal(expected,a['phase_valid']):raise ValueError('Weak modal phases must stay masked.')
    j=cfg['field_wavelength_index']
    if a['computed_bin'][j]:verify_field(a,spec,j)
    elif any(key in a for key in ('electric_z','magnetic_y','modal_shapes')):raise ValueError('Uncomputed wavelength cannot own a modal field.')
    return a


def verify_field(a,spec,j):
    sec=spec['sections'];K=spec['mode_count'];N=spec['transverse_cells'];nx=spec['field_x_samples'];span=spec['span_y_um']
    dy=span/N;w=a['wavelength_um'][j];k0=2*np.pi/w;ny=N-1
    x=np.linspace(sec[0]['left_um'],sec[-1]['right_um'],nx)
    y=np.linspace(-span/2,span/2,N+1)[1:-1]
    close(a['x_um'],x,'Field x coordinates differ.');close(a['y_um'],np.linspace(-span/2,span/2,N+1),'Field y coordinates differ.')
    if a['modal_shapes'].shape!=(len(sec),ny,K) or a['forward_left'].shape!=(len(sec),K,2) or a['backward_right'].shape!=(len(sec),K,2):
        raise ValueError('Saved basis or excitation shapes differ.')
    for name in ('electric_z','magnetic_y','magnetic_x'):
        if a[name].shape!=(2,N+1,nx) or a[name].dtype!=np.complex128 or not np.isfinite(a[name]).all():
            raise ValueError('Complex physical field is missing or has the wrong axes.')
    # Independently check the discrete Helmholtz equation at every physical transverse node.
    for i,s in enumerate(sec):
        v=a['modal_shapes'][i];b=a['beta'][j,i]
        center=s['center_y_um'];width=s['width_um']
        f=np.clip((np.minimum(y+dy/2,center+width/2)-np.maximum(y-dy/2,center-width/2))/dy,0,1)
        eps=spec['cladding_index']**2+f*(s['index']**2-spec['cladding_index']**2)
        op=np.diff(np.pad(v,((1,1),(0,0))),n=2,axis=0)/dy**2+(k0**2*eps[:,None])*v
        close(op,v*b[None,:]**2,'Stored transverse modes violate the finite-wall Helmholtz operator.',atol=1e-8)
        close(dy*v.T@v,np.eye(K),'Transverse basis normalization changed.')
        sl=(x>=s['left_um']) & ((x<s['right_um']) if i+1<len(sec) else (x<=s['right_um']))
        E,H=section_fields(Basis(y,eps,v,b,0),k0,a['forward_left'][i],a['backward_right'][i],x[sl]-s['left_um'],s['right_um']-s['left_um'])
        close(a['electric_z'][:,1:-1,sl],E,'Stored Ez differs from its actual propagating and decaying modes.')
        close(a['magnetic_y'][:,1:-1,sl],H,'Stored Hy differs from its signed modal derivatives.')
        close(a['epsilon_interior'][:,sl],np.broadcast_to(eps[:,None],(ny,sl.sum())),'Material map differs from physical sections.')
    close(a['electric_z'][:,[0,-1]],np.zeros((2,2,nx)),'Finite-wall tangential E must vanish.')
    close(a['magnetic_x'],np.gradient(a['electric_z'],dy,axis=1,edge_order=2)/(1j*k0),'Transverse Hx must agree with the measured Ez derivative.')
    # Full transverse Poynting flux includes forward/backward and evanescent interference.
    measured=-.5*dy*np.sum((a['electric_z']*a['magnetic_y'].conj()).real,axis=1)
    outward=a['all_channel_power'][j].sum(axis=1)
    signed=np.array([outward[1,0],-outward[0,1]])
    if a['valid_bin'][j]:
        close(measured,np.broadcast_to(signed[:,None],measured.shape),'Sampled Ez/Hy flux differs from outgoing power at the external ports.',atol=1e-7)



def response(directory,port=0,component='Ez',expected_config=None):
    with open_artifact(Path(directory)/'metadata.json') as stream:meta=json.load(stream)
    cfg=meta['config']
    if expected_config is not None and cfg!=expected_config:raise ValueError('Result configuration differs from the submitted study.')
    if port not in (0,1) or component not in ('Ez','Hx','Hy'):raise ValueError('Choose a physical incident port and TE field component.')
    a=read_arrays(directory,cfg,meta);rows=[]
    for j,w in enumerate(a['wavelength_um']):
        row={'wavelength_um':float(w),'computed':bool(a['computed_bin'][j]),'valid':bool(a['valid_bin'][j]),'reasons':meta['reasons'][j]}
        if row['computed']:
            s=a['s'][j];P=a['all_channel_power'][j]
            row.update(s_real=s.real.tolist(),s_imag=s.imag.tolist(),power=(abs(s)**2).tolist(),phase_valid=a['phase_valid'][j].tolist(),
                       flux_to_all_channels=P.sum(axis=(0,1)).tolist(),maximum_interface_jump=float(np.max(a['interface_relative_jump'][j],initial=0)),
                       condition=float(a['condition'][j]),reciprocity=float(a['reciprocity'][j]),open_counts=a['open_count'][j].astype(int).tolist(),
                       outgoing_power_by_side_and_mode=P[:,:,port].tolist(),
                       beta_real_per_um=a['beta'][j].real.tolist(),beta_imag_per_um=a['beta'][j].imag.tolist())
        rows.append(row)
    field=None;j=cfg['field_wavelength_index']
    if a['valid_bin'][j]:
        raw=a[{'Ez':'electric_z','Hx':'magnetic_x','Hy':'magnetic_y'}[component]][port]
        field={'component':component,'incident_port':port,'wavelength_um':float(a['wavelength_um'][j]),'real':raw.real.tolist(),
               'imag':raw.imag.tolist(),'x_um':a['x_um'].tolist(),'y_um':a['y_um'].tolist(),'epsilon_interior':a['epsilon_interior'].tolist()}
    return {'rows':rows,'field':field,'field_wavelength_index':j,'metadata':meta}
