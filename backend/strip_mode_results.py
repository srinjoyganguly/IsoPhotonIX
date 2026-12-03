"""Read persisted full-vector MPB fields and reconstruct modal observables from the samples."""
import json
from pathlib import Path

import numpy as np

from .strip_mode_geometry import strip_spec


def read_fields(directory,config,metadata):
    spec=strip_spec(config);m=metadata['metrics']
    if (metadata.get('config')!=config or metadata.get('solver')!='mpb' or metadata.get('device')!='cpu'
            or metadata.get('actual_device')!='CPU' or metadata.get('dimensions')!='2D cross-section'):
        raise ValueError('Stored strip mode has a different physical project, device or field dimension.')
    with np.load(Path(directory)/'arrays.npz',allow_pickle=False) as raw:
        names={'y_um','z_um','epsilon','electric','displacement','magnetic','power_x'}
        if set(raw.files)!=names:
            raise ValueError('The transverse mode requires complete complex E, D and H fields.')
        arrays={k:raw[k] for k in names}
    y,z=arrays['y_um'],arrays['z_um'];shape=(len(y),len(z))
    eps=arrays['epsilon'];e,h,d=[arrays[k] for k in ('electric','magnetic','displacement')]
    sy,sz=spec['span_y_um'],spec['span_z_um']
    if min(shape)<4:raise ValueError('Insufficient native transverse field samples.')
    dA=sy*sz/(shape[0]*shape[1])
    if (min(shape)<4 or np.prod(shape)>400_000 or list(shape)!=metadata['grid_shape_yz']
            or [sy,sz]!=metadata['span_yz_um'] or eps.shape!=shape or arrays['power_x'].shape!=shape
            or any(v.shape!=(3,*shape) or v.dtype!=np.complex128 for v in (e,h,d))
            or any(not np.isfinite(v).all() for v in arrays.values()) or np.min(eps)<=0
            or any(a.ndim!=1 or not np.allclose(a,span*(np.arange(len(a))/len(a)-.5),rtol=0,atol=1e-12)
                   for a,span in [(y,sy),(z,sz)])):
        raise ValueError('Native mode grid, field components or transverse coordinates are inconsistent.')
    # MPB uses an effective tensor at interfaces. Only homogeneous sites
    # more than one cell from either physical face have known scalar values.
    core_eps=spec['core_index']**2;clad_eps=spec['cladding_index']**2
    dy=sy/shape[0];dz=sz/shape[1]
    within_y=abs(y[:,None]) < spec['width_um']/2-dy
    within_z=abs(z[None,:]) < spec['height_um']/2-dz
    outside=(abs(y[:,None]) > spec['width_um']/2+dy)|(abs(z[None,:]) > spec['height_um']/2+dz)
    if (np.any(abs(eps[within_y & within_z]-core_eps)>1e-5)
            or np.any(abs(eps[outside]-clad_eps)>1e-5)
            or np.any(eps<clad_eps-1e-5) or np.any(eps>core_eps+1e-5)):
        raise ValueError('Native dielectric values disagree with the physical core or its uniform cladding.')
    totals=np.sum(abs(e)**2,axis=0);norm=float(totals.sum())
    if norm<=0:raise ValueError('No finite modal electric intensity.')
    power=.5*np.real(e[1]*h[2].conj()-e[2]*h[1].conj());flux=float(dA*power.sum())
    energy=dA*.25*float(np.sum(np.real(e.conj()*d)+abs(h)**2))
    if (not np.allclose(arrays['power_x'],power,rtol=1e-12,atol=1e-12) or abs(flux-1)>1e-9 or energy<=0):
        raise ValueError('Signed Poynting flux, normalization or stored electromagnetic energy is inconsistent.')
    expected_axis=1 if config['family']=='quasi-TE' else 2
    dominant=e[expected_axis];anchor=tuple(m['anchor_yz_index'])
    if len(anchor)!=2 or any(type(k) is not int or not 0<=k<n for k,n in zip(anchor,shape)):
        raise ValueError('Invalid modal phase anchor.')
    if (not np.isclose(abs(dominant[anchor]),abs(dominant).max(),rtol=1e-10,atol=0)
            or dominant[anchor].real<=0 or abs(dominant[anchor].imag)>abs(dominant[anchor])*1e-10):
        raise ValueError('Saved mode has lost its native shared phase gauge.')
    freq=m['frequency_per_um'];neff=m['n_eff'];wave=config['wavelength_um']
    if not spec['cladding_index']<neff<spec['core_index'] or not np.isfinite(freq) or freq<=0:
        raise ValueError('Expected a real forward guided propagation constant.')
    # For exp(+iβx-iωt), Ampère gives K × H = -ωD. The periodic Fourier
    # harmonics independently tie the reported propagation constant to the fields.
    # Keep only well-resolved transverse frequencies, excluding Nyquist aliases.
    beta=2*np.pi*neff/wave;omega=2*np.pi*freq
    ky=2*np.pi*np.fft.fftfreq(shape[0],d=dy)[:,None]
    kz=2*np.pi*np.fft.fftfreq(shape[1],d=dz)[None,:]
    harmonics=(abs(ky)<=np.pi/(2*dy)+1e-10)&(abs(kz)<=np.pi/(2*dz)+1e-10)
    hf=np.fft.fft2(h,axes=(1,2));df=np.fft.fft2(d,axes=(1,2))
    curl=np.stack((ky*hf[2]-kz*hf[1],kz*hf[0]-beta*hf[2],beta*hf[1]-ky*hf[0]))
    rhs=-omega*df[:,harmonics]
    reference_norm=np.linalg.norm(rhs)
    if not np.isfinite(reference_norm) or reference_norm==0 or np.linalg.norm(curl[:,harmonics]-rhs)>1e-5*reference_norm:
        raise ValueError('The reported propagation constant and native H,D fields violate Maxwell’s curl equation.')
    fractions=np.sum(abs(e)**2,axis=(1,2))/norm
    edge=(abs(y[:,None])>=.4*sy)|(abs(z[None,:])>=.4*sz)
    metrics={'mode_area_um2':dA*norm**2/np.sum(totals**2),'power_integral':flux,
             'energy_velocity_over_c':flux/energy,'electric_component_fraction':fractions,
             'edge_intensity_fraction':totals[edge].sum()/norm,'beta_rad_per_um':2*np.pi*neff/wave,
             'relative_frequency_residual':abs(freq*wave-1.)}
    for axis,key in [(0,'dominant_even_overlap_y'),(1,'dominant_even_overlap_z')]:
        reflected=dominant.take((-np.arange(shape[axis]))%shape[axis],axis=axis)
        metrics[key]=np.vdot(dominant,reflected).real/np.vdot(dominant,dominant).real
    w,hgt=spec['width_um'],spec['height_um']
    expected_sites={'centre':(0.,0.),'core_interior':(.17*w,-.13*hgt),'upper_cladding':(0.,.25*(sz+hgt)),
                    'lateral_cladding':(.25*(sy+w),0.)}
    if set(metadata['point_samples'])!=set(expected_sites):
        raise ValueError('The native field reference points do not cover both materials.')
    max_eps=0.;max_field=0.
    scales={k:np.max(abs(arrays[k]),axis=(1,2)) for k in ('electric','displacement','magnetic')}
    for label,(yp,zp) in expected_sites.items():
        row=metadata['point_samples'][label]
        if not np.allclose(row['position_um'],[yp,zp],rtol=0,atol=1e-12):
            raise ValueError('Native point measurement refers to another position.')
        coords=np.array([(yp/sy+.5)*len(y),(zp/sz+.5)*len(z)])
        lower=np.floor(coords).astype(int);fy,fz=coords-lower
        def at(a):
            return sum(a[..., (lower[0]+i)%len(y),(lower[1]+j)%len(z)]*wy*wz
                       for i,wy in enumerate((1-fy,fy)) for j,wz in enumerate((1-fz,fz)))
        if abs(float(at(eps))-row['epsilon'])>1e-8:
            raise ValueError('Native dielectric sample disagrees with its coordinate on the stored grid.')
        target=spec['core_index'] if label in ('centre','core_interior') else spec['cladding_index']
        max_eps=max(max_eps,abs(row['epsilon']-target**2))
        for k,scale in scales.items():
            pair=np.asarray(row[k+'_re_im'])
            if pair.shape!=(3,2) or not np.isfinite(pair).all():raise ValueError('Invalid complex field sample.')
            err=float(np.max(abs(pair[:,0]+1j*pair[:,1]-at(arrays[k]))/np.maximum(scale,1e-30)))
            if not np.isclose(row[k+'_relative_interpolation_error'],err,atol=1e-10,rtol=1e-7):
                raise ValueError('Native complex vector sample differs from the reported interpolation error.')
            max_field=max(max_field,err)
    metrics.update(point_max_relative_field_error=max_field,point_max_dielectric_error=max_eps)
    if any(not np.allclose(m[k],v,rtol=1e-9,atol=1e-10) for k,v in metrics.items()):
        raise ValueError('Reported mode area, field fraction, phase, propagation constant or power differs from saved fields.')
    checks={'fixed_frequency':metrics['relative_frequency_residual']<=1e-7,'expected_polarization':fractions[expected_axis]>.5,
            'mirror_y':metrics['dominant_even_overlap_y']>=.97,'mirror_z':metrics['dominant_even_overlap_z']>=.97,
            'low_supercell_edge_intensity':metrics['edge_intensity_fraction']<=.005,
            'physical_material_samples':max_eps<=1e-5,'physical_field_samples':max_field<=1e-6,
            'group_energy_velocity':abs(metrics['energy_velocity_over_c']-m['native_group_velocity_over_c'])<=.005}
    reasons=[k for k,v in checks.items() if not v]
    if reasons!=m['qualification_reasons'] or m['qualified'] is not (not reasons):
        raise ValueError('Saved mode qualification conflicts with the physically measured field.')
    return arrays


def response(directory,config,quantity='intensity'):
    metadata=json.loads((Path(directory)/'metadata.json').read_bytes())
    a=read_fields(directory,config,metadata)
    fields={'intensity':lambda:np.sum(abs(a['electric'])**2,axis=0),'power_x':lambda:a['power_x'],
            'epsilon':lambda:a['epsilon']}
    if quantity in fields:
        v=fields[quantity]()
    elif len(quantity)==7 and quantity[0] in 'EHD' and quantity[1] in 'xyz' and quantity[2:] in ('_real','_imag'):
        raw=a[{'E':'electric','H':'magnetic','D':'displacement'}[quantity[0]]]['xyz'.index(quantity[1])]
        v=raw.real if quantity.endswith('real') else raw.imag
    else:
        raise ValueError('Choose intensity, power_x, epsilon, or a real or imaginary vector component.')
    stride_y=max(1,(len(a['y_um'])+191)//192);stride_z=max(1,(len(a['z_um'])+191)//192)
    return dict(metadata=metadata,quantity=quantity,y_um=a['y_um'][::stride_y].tolist(),z_um=a['z_um'][::stride_z].tolist(),
                field=v[::stride_y,::stride_z].T.tolist(),display_order='z,y',display_stride=[stride_y,stride_z],
                native_min=float(v.min()),native_max=float(v.max()))
