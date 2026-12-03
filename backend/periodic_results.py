"""Persist and independently check native Fourier coefficients, order powers and reconstructed fields."""
from importlib.metadata import version
import hashlib
import json
from pathlib import Path

import numpy as np

from .periodic import PeriodicTE, field_axes, solve_periodic


POWER_BALANCE_TOLERANCE=1e-10


def acquire(config, output):
    spec=PeriodicTE.model_validate(config)
    result=solve_periodic(config)
    rows=result['samples']
    n=len(result['orders'])
    valid=np.array([row['valid'] for row in rows])
    frequency=np.asarray(spec.wavelength_um)
    arrays={'wavelength_um':frequency,'orders':np.array(result['orders'],dtype=np.int32),'valid_bin':valid}
    for name in ('r','t'):
        a=np.full((len(rows),n),np.nan+1j*np.nan)
        powers=np.full((len(rows),n),np.nan)
        for k,row in enumerate(rows):
            if row['valid']:
                a[k]=np.array(row[name+'_real'])+1j*np.array(row[name+'_imag'])
                powers[k]=row['order_'+name.upper()]
        arrays[name],arrays['power_'+name]=a,powers
    field_index=spec.field_wavelength_index if spec.field_wavelength_index is not None else len(rows)//2
    field_key,component=('magnetic','Hy') if spec.study_type=='periodic-tm' else ('electric','Ey')
    profile=rows[field_index].get('field_profile')
    if profile is not None:
        arrays.update(x_um=np.array(profile['x_um']),depth_um=np.array(profile['depth_um']),
                      epsilon=np.array(profile['epsilon']))
        arrays[field_key]=np.array(profile[field_key+'_real'])+1j*np.array(profile[field_key+'_imag'])
    np.savez_compressed(output/'arrays.npz',**arrays)
    with (output/'arrays.npz').open('rb') as stream:
        array_hash=hashlib.file_digest(stream,'sha256').hexdigest()
    versions={'numpy':version('numpy'),'pydantic':version('pydantic')}
    if spec.device=='gpu':
        versions.update(jax=version('jax'),jaxlib=version('jaxlib'))
    return {'solver':'fourier-modal','device':spec.device,'actual_device':result['actual_device'],
            'device_name':result['actual_device'],'array_sha256':array_hash,'versions':versions,'dimensions':'2D',
            'precision':'complex128','field_component':component,'field_units':f'relative to unit incident {component} amplitude',
            'field_wavelength_index':field_index,'field_reason':rows[field_index].get('field_reason') or rows[field_index].get('reason'),'field_sampling':'Complex Fourier expansion sampled within the physical stack.',
            'source':{'type':'unit-amplitude monochromatic plane wave per wavelength','incidence_deg':spec.incidence_deg,
                      'polarization':('TM, Hy' if field_key=='magnetic' else 'TE, Ey')+' along invariant bars'},
            'boundaries':{'x':'Bloch periodic','z':'outgoing homogeneous half-spaces','y':'invariant'},
            'reasons':[row.get('reason') for row in rows],
            'continuity_residual':[row.get('continuity_residual') for row in rows],
            'total_seconds':result['elapsed_s'],
            'timings':{'synchronized_solver_wall_s':result['elapsed_s'],
                       'cuda_event_elapsed_seconds':result.get('cuda_event_elapsed_seconds'),
                       'cuda_event_scope':result.get('cuda_timing_scope')},
            'reference_planes':result['reference_planes'],'normalization':result['normalization']}


def _validate_field(a, spec, index, axes, key):
    x,depth=axes
    scalar=a[key]
    shape=(len(depth),len(x))
    if (scalar.shape!=shape or a['epsilon'].shape!=shape or scalar.dtype!=np.complex128 or
        not all(np.isfinite(a[name]).all() for name in ('x_um','depth_um','epsilon',key))):
        raise ValueError('Invalid sampled periodic field grid.')
    for name,axis in zip(('x_um','depth_um'),axes):
        if a[name].shape!=axis.shape or not np.allclose(a[name],axis,atol=1e-12,rtol=0):
            raise ValueError('Saved field positions differ from the physical cell.')

    # Ey for TE or Hy for TM. The unit incident scalar is defined at the front face.
    k0=2*np.pi/spec.wavelength_um[index]
    incident_kx=k0*spec.top_index*np.sin(np.deg2rad(spec.incidence_deg))
    lateral_k=incident_kx+2*np.pi*a['orders']/spec.period_um
    harmonics=np.exp(1j*np.outer(x,lateral_k))
    front=np.exp(1j*incident_kx*x)+harmonics@a['r'][index]
    rear=harmonics@a['t'][index]
    phase_shift=np.exp(1j*incident_kx*spec.period_um)
    for observed,expected in ((scalar[0],front),(scalar[-1],rear),(scalar[:,-1],scalar[:,0]*phase_shift)):
        if not np.allclose(observed,expected,rtol=2e-9,atol=2e-8):
            raise ValueError('Sampled field disagrees with the exterior complex amplitudes or Bloch phase.')

    faces=np.r_[0.,np.cumsum([layer.thickness_um for layer in spec.layers])]
    owner=np.minimum(np.searchsorted(faces,depth,side='right')-1,len(spec.layers)-1)
    for j,layer in enumerate(spec.layers):
        distance=np.abs((x/spec.period_um-layer.centre_fraction+.5)%1.-.5)
        ridge=np.ones(x.shape,dtype=bool) if layer.fill==1. else distance<layer.fill/2
        mask=np.where(ridge,layer.ridge_index**2,layer.groove_index**2)
        if not np.array_equal(a['epsilon'][owner==j],np.broadcast_to(mask,(np.count_nonzero(owner==j),len(x)))):
            raise ValueError('Saved relative permittivity differs from the physical layer masks.')


def read_arrays(output,config):
    from .archive_io import open_artifact
    spec=PeriodicTE.model_validate(config)
    field_key='magnetic' if spec.study_type=='periodic-tm' else 'electric'
    core={'wavelength_um','orders','valid_bin','r','t','power_r','power_t'}
    allowed=core|{'x_um','depth_um','epsilon',field_key}
    with open_artifact(Path(output)/'arrays.npz') as stream, np.load(stream,allow_pickle=False) as stored:
        fields=set(stored.files)
        if not core<=fields<=allowed or len(stored.files)!=len(fields):
            raise ValueError('Stored periodic array members differ from the expected field and spectra.')
        for member in stored.zip.infolist():
            # 160,000 complex128 field values plus an ordinary NumPy header.
            if member.file_size>160000*16+4096:
                raise ValueError('Stored periodic array exceeds the physical sampling limit.')
        a={key:stored[key] for key in fields}
    h=spec.half_orders
    if not np.array_equal(a['orders'],np.arange(-h,h+1)) or not np.array_equal(a['wavelength_um'],spec.wavelength_um):
        raise ValueError('Saved diffraction coordinates differ from the requested native basis.')
    valid=a['valid_bin']
    if valid.dtype!=np.dtype(bool) or valid.shape!=(len(spec.wavelength_um),):
        raise ValueError('Invalid diffraction qualification mask.')
    x=spec.top_index*np.sin(np.deg2rad(spec.incidence_deg))+a['orders'][None,:]*a['wavelength_um'][:,None]/spec.period_um
    qincident=spec.top_index*np.cos(np.deg2rad(spec.incidence_deg))
    for name,index in [('r',spec.top_index),('t',spec.bottom_index)]:
        coef=a[name]
        power=a['power_'+name]
        if coef.shape!=x.shape or coef.dtype!=np.complex128 or power.shape!=x.shape or not np.isfinite(coef[valid]).all():
            raise ValueError('Invalid saved modal coefficient grid.')
        expected=np.sqrt(np.maximum(0,index**2-x[valid]**2))/qincident * abs(coef[valid])**2
        if spec.study_type=='periodic-tm':
            expected*=spec.top_index**2/index**2
        if not np.isfinite(power[valid]).all() or not np.allclose(power[valid],expected,atol=1e-12,rtol=1e-10):
            raise ValueError('Saved diffraction efficiency differs from normalized normal power.')
        if not all(np.isnan(values[~valid]).all() for values in (coef.real,coef.imag,power)):
            raise ValueError('Unqualified diffraction data must remain undefined.')
    field_index=spec.field_wavelength_index if spec.field_wavelength_index is not None else len(valid)//2
    balance=np.abs(1-np.sum(a['power_r'][valid]+a['power_t'][valid],axis=1))
    if np.any(balance>POWER_BALANCE_TOLERANCE):
        raise ValueError('Qualified lossless diffraction power exceeds the energy-balance tolerance.')
    keys={'x_um','depth_um','epsilon',field_key}
    axes=field_axes(spec,spec.wavelength_um[field_index]) if valid[field_index] else None
    if (keys & a.keys())!=(keys if axes is not None else set()):
        raise ValueError('Reconstructed field presence must match the selected native wavelength.')
    if axes is not None:
        _validate_field(a,spec,field_index,axes,field_key)
    return a


def measured_arrays(output,expected_config=None):
    path=Path(output)
    from .archive_io import open_artifact
    with open_artifact(path/'metadata.json') as stream:
        m=json.load(stream)
    cfg=m['config']
    if expected_config is not None and expected_config!=cfg:
        raise ValueError('The saved diffraction metadata has different settings from the run record.')
    if m.get('array_sha256'):
        with open_artifact(path/'arrays.npz') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=m['array_sha256']:
                raise ValueError('The saved diffraction arrays differ from the acquisition checksum.')
    return m,read_arrays(path,cfg)


def response(output,expected_config=None):
    m,a=measured_arrays(output,expected_config)
    cfg=m['config']
    samples=[]
    for j,w in enumerate(a['wavelength_um']):
        row={'wavelength_um':float(w),'valid':bool(a['valid_bin'][j]),'reason':m['reasons'][j]}
        if row['valid']:
            for k in ('r','t'):
                c=a[k][j]
                p=a['power_'+k][j]
                row.update({k+'_real':c.real.tolist(),k+'_imag':c.imag.tolist(),'order_'+k.upper():p.tolist(),k.upper():float(p.sum())})
            row['continuity_residual']=m['continuity_residual'][j]
        samples.append(row)
    f=None
    key,component=('magnetic','Hy') if cfg['study_type']=='periodic-tm' else ('electric','Ey')
    if key in a:
        real,imag=a[key].real.tolist(),a[key].imag.tolist()
        f={'x_um':a['x_um'].tolist(),'depth_um':a['depth_um'].tolist(),'component':component,
           'real':real,'imag':imag,key+'_real':real,key+'_imag':imag,'epsilon':a['epsilon'].tolist(),
           'wavelength_um':cfg['wavelength_um'][m['field_wavelength_index']]}
    return {'orders':a['orders'].tolist(),'samples':samples,'field':f,'metadata':m}
