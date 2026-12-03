"""Reduce signed, physical-area finite-grating E/H fields and compare full and y-electric-wall acquisitions."""
import argparse
import json
from pathlib import Path

import numpy as np

from backend.adapters.fdtdx_ports3d_adapter import modal_amplitudes
from scripts.calibrate_finite_grating import WL, normal_flux
from scripts.lumerical_grating3d import reflected_fiber_amplitude
from scripts.measure_finite_metric import array_sha, sha


def widths(edges, node, inset=0.):
    """Bounded nearest-sample quadrature with the requested physical aperture."""
    edges=np.asarray(edges)
    centers=edges[:-1] if node else (edges[:-1]+edges[1:])/2
    border=np.r_[edges[0],(centers[:-1]+centers[1:])/2,edges[-1]]
    low,high=(inset,inset) if np.isscalar(inset) else inset
    weights=np.maximum(0.,np.minimum(border[1:],edges[-1]-high)-np.maximum(border[:-1],edges[0]+low))
    if not np.isclose(weights.sum(),edges[-1]-edges[0]-low-high,atol=1e-11) or np.count_nonzero(weights)<3:
        raise ValueError('Incomplete physical sampling aperture.')
    return weights


def native_pair(directory,geometry,mesh,device,stage,domain):
    pair={}
    for role in ('reference','device'):
        stem=f'{geometry}-{domain}-{mesh}nm-{role}-{stage}-{device}'
        path=directory/(stem+'.json'); row=json.loads(path.read_bytes())
        archive=directory/(stem+'.npz')
        scope=(row['geometry'],row['domain'],row['local_tooth_nm'],row['role'],row['measured_stage'])
        if scope!=(geometry,domain,mesh,role,stage):
            raise ValueError('Native field receipt differs from its selected geometry, role, mesh or stage.')
        if sha(archive)!=row['raw_sha256'] or row['requested_target']!=device or row['performance']['platform']!=device:
            raise ValueError('Native field archive or selected device does not match its acquisition.')
        with np.load(archive,allow_pickle=False) as raw:
            arrays={k:raw[k] for k in raw.files}
        pair[role]=(row,arrays)
    ref,inc=pair['reference'];dev,obj=pair['device']
    for k in ('geometry','local_tooth_nm','source_eh_sha256','source_delay_sha256','source_z_lower_edge_um','upper_z_lower_edge_um',
              'output_x_lower_edge_um','represented_shape','dt_seconds','grid_implementation_sha256','fdtdx_version','protocol_sha256'):
        if ref[k]!=dev[k]:
            raise ValueError('Incident and device disagree on '+k)
    for k in ('worker_sha256','upper_z_colocated_um','observation_implementation_sha256','curved_geometry_sha256','fiber_implementation_sha256',
              'evolution_implementation_sha256','restart_implementation_sha256','duration_implementation_sha256',
              'physical_study','study_implementation_sha256','study_dispatch_sha256','base_grating_protocol_sha256'):
        if ref.get(k)!=dev.get(k):
            raise ValueError('Incident and device use different physical sources or acquisition programs at '+k)
    common=min(len(ref['native_index_windows']),len(dev['native_index_windows']))
    if ref['native_index_windows'][:common]!=dev['native_index_windows'][:common]:
        raise ValueError('Reference and device use different physical sampling schedules.')
    for k in ('edges_x_um','edges_y_um','edges_z_um','upper_x_edges_um','upper_y_edges_um','port_y_edges_um','port_z_edges_um','wavelength_um'):
        np.testing.assert_array_equal(inc[k],obj[k])
    return pair


def sdk_basis(data,geometry="tidy3d"):
    from scipy.interpolate import RegularGridInterpolator
    import tidy3d as td
    from scripts.compare_grating_tidy_receiver import receiver
    if geometry in ("ansys-compact","lumerical"):
        from scripts.metric_focusing_setup import strip_mode
        modes,neff=strip_mode()
        center_z=.11
    else:
        modes,neff=receiver()
        center_z=.13
    y,z=data['port_y_edges_um'],data['port_z_edges_um']
    yy,zz=np.meshgrid(y[:-1],(z[1:]+z[:-1])/2,indexing='ij')
    basis=np.empty((2,len(WL),3,*yy.shape),dtype=complex)
    np.testing.assert_array_equal(data['wavelength_um'],WL)
    for f,wave in enumerate(WL):
        for kind,letter in enumerate(('E','H')):
            for ci,axis in enumerate('xyz'):
                values=getattr(modes,letter+axis).sel(f=td.C_0/wave,method='nearest').isel(mode_index=0).squeeze().transpose('y','z')
                interp=RegularGridInterpolator((values.y,values.z),values.values,bounds_error=False,fill_value=0)
                basis[kind,f,ci]=interp((yy,zz))*(td.ETA_0 if kind else 1.)
        center=basis[0,f,1,np.argmin(abs(y[:-1])),np.argmin(abs((z[1:]+z[:-1])/2-center_z))]
        if abs(center)<1e-6*np.max(abs(basis[0,f,1])):
            raise ValueError('The receiver modal phase is unresolved at its registered phase anchor.')
        basis[:,f]*=np.exp(-1j*np.angle(center))
    return basis,np.asarray(neff)


def spectral(pair,basis,inset=0.):
    _,inc=pair['reference'];_,obj=pair['device']
    cut=lambda axis:inset.get(axis,0.) if isinstance(inset,dict) else inset
    u=np.sqrt(widths(inc['upper_x_edges_um'],True,cut('upper_x'))[:,None]*widths(inc['upper_y_edges_um'],True,cut('upper_y'))[None,:])
    p=np.sqrt(widths(obj['port_y_edges_um'],True,cut('port_y'))[:,None]*widths(obj['port_z_edges_um'],False,cut('port_z'))[None,:])
    sampled=basis*p
    ports=[]
    for j in range(len(obj['upper'])):
        src=inc['upper'][min(j,len(inc['upper'])-1),...,0]*u; field=obj['upper'][j,...,0]*u
        pin=-normal_flux(src,1.)
        if not np.all(np.isfinite(pin)&(pin>0)):
            raise ValueError('Incident flux does not travel toward the chip at every measured wavelength.')
        guide=obj['output'][j,:,:,0]*p
        amplitudes,mode_power=modal_amplitudes(guide,*sampled,1.)
        s21=amplitudes[:,1]/np.sqrt(pin)
        s11=reflected_fiber_amplitude(field-src,src,pin,1.)
        ports.append(dict(s21=s21,s11=s11,power=abs(s21)**2,incident=pin,mode_power=mode_power))
    return {k:np.stack([p[k] for p in ports]) for k in ports[0]}


def as_complex(values):
    return {'real':values.real.tolist(),'imag':values.imag.tolist()}


def summarize(directory,geometry,mesh,device,stage,output_basis=None):
    pairs={v:native_pair(directory,geometry,mesh,device,stage,v) for v in ('full','mirror-y')}
    data=pairs['full']['device'][1]
    basis,neff=sdk_basis(data,geometry)
    if output_basis:
        with output_basis.open('xb') as fp:
            np.savez_compressed(fp,basis=basis,neff=neff,y_edges_um=data['port_y_edges_um'],z_edges_um=data['port_z_edges_um'],wavelength_um=WL)
    results={}
    for d,pair in pairs.items():
        obs=spectral(pair,basis)
        role_meta={k:{a:m[a] for a in ('raw_sha256','worker_sha256','grid_implementation_sha256','epsilon_sha256',
                           'source_eh_sha256','source_delay_sha256','executed_steps','half_y_shape','represented_shape','dt_seconds','window_fs','performance')}
                   for k,(m,_) in pair.items()}
        results[d]=dict(metadata=role_meta,receiver_index=neff.tolist(),receiver_basis_sha256=array_sha(basis),incident_power=obs['incident'].tolist(),
                       guided_power=obs['power'].tolist(),s21=as_complex(obs['s21']),s11=as_complex(obs['s11']))
    a,b=(spectral(pairs[k],basis) for k in ('full','mirror-y'))
    fields={}
    for role,name in (('reference','upper'),('device','upper'),('device','output')):
        x,y=(pairs[k][role][1][name][-1].astype(np.complex128) for k in ('full','mirror-y'))
        axes=tuple(range(1,x.ndim))
        fields[role+'_'+name+'_relative_l2']=(np.sqrt((abs(x-y)**2).sum(axis=axes)/(abs(x)**2).sum(axis=axes))).tolist()
    power=abs(a['power'][-1]-b['power'][-1]);back=abs(a['s11'][-1]-b['s11'][-1]);amp=abs(a['s21'][-1]-b['s21'][-1])
    return dict(scope=('Curved eight-tooth compact tilted-fiber control, with a separate local SDK projection onto the 500 nm strip. The nominal filed Ansys device has 38 curved periods.' if geometry=='ansys-compact' else 'Straight eight-tooth compact three-dimensional mirror control. Local SDK projection onto the physical 500 nm output strip. The Tidy3D device has twenty teeth.'),
                wavelength_um=WL.tolist(),domains=results,native_field_comparison=fields,
                power_difference_pp=(100*power).tolist(),s11_complex_difference=back.tolist(),s21_complex_difference=amp.tolist(),
                equivalent=bool(np.max(power)<=.005 and np.max(back)<=.002 and np.max(amp)<=.01 and max(max(v) for v in fields.values())<=.01))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--save-basis',type=Path);p.add_argument('--mesh-nm',type=int,default=40)
    p.add_argument('--geometry',choices=('compact','ansys-compact'),default='compact');a=p.parse_args()
    r=summarize(a.data,a.geometry,a.mesh_nm,'cpu','smoke',a.save_basis)
    with a.output.open('x') as fp:
        json.dump(r,fp,indent=2,allow_nan=False);fp.write('\n')
    print(r['equivalent'],r['power_difference_pp'],r['native_field_comparison'])
