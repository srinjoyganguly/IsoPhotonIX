"""Save a native sparse solution and audit its residual, boundary flux and signed amplitudes using NumPy."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import numpy as np
from .archive_io import open_artifact
from .fdfd_geometry import native_cell
from .fdfd_periodic import FLUX_LIMIT, RESIDUAL_LIMIT, UnresolvedChannel, channel_basis, exterior, material_grid, solve_periodic


def field_conventions():
    return {
        'device_name':'CPU / SciPy sparse complex128',
        'precision':'complex128',
        'dimensions':'2D',
        'field_component':'Ey',
        'field_units':'relative to unit incident Ey amplitude',
        'normalization':'Unit incident Ey at the upper face. Signed powers use the discrete outgoing normal flux.',
        'boundaries':{'x':'Bloch periodic','depth':'discrete outgoing homogeneous half-spaces','y':'invariant'},
    }


def acquire(config,output):
    spec=native_cell(config);arrays,diag=solve_periodic(config)
    target=Path(output)/'arrays.npz'
    np.savez_compressed(target,**arrays)
    with target.open('rb') as stream:
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
    layout=spec.layout()
    return {**diag,**field_conventions(),'solver':'fdfd','device':'cpu','actual_device':'CPU',
            'field_wavelength_index':spec.field_wavelength_index,'array_sha256':digest,
            'grid_shape':layout['grid_shape'],'cell_pitch_um':layout['cell_pitch_um'],'reference_planes':{'front_depth_um':0.,'rear_depth_um':sum(l.thickness_um for l in spec.layers)},
            'relative_residual_limit':RESIDUAL_LIMIT,'flux_imbalance_limit':FLUX_LIMIT,
            'timings':{'synchronized_solver_wall_s':diag['total_seconds'],'cuda_event_elapsed_seconds':None},
            'versions':{key:version(key) for key in ('numpy','scipy')}}


def check_field(spec,wave,field,x,epsilon,modes):
    nz,nx=epsilon.shape;dz,dx=spec.layout()['cell_pitch_um']
    twist=np.exp(1j*modes['beta']*spec.period_um)
    left=np.roll(field,1,axis=1);left[:,0]*=twist.conjugate()
    right=np.roll(field,-1,axis=1);right[:,-1]*=twist
    q=modes['matrix'];c=modes['incident'];theta0=modes['front'][c]
    incident=np.exp(1j*modes['beta']*x-.5j*theta0)
    injection=incident*(np.exp(-1j*theta0)-np.exp(1j*theta0))
    def outgoing(row,theta):
        return q@(np.exp(1j*theta)*(q.conj().T@row))
    front=outgoing(field[0],modes['front'])+injection
    rear=outgoing(field[-1],modes['rear'])
    longitudinal=np.vstack([front,field[:-1]])+np.vstack([field[1:],rear])-2*field
    medium=np.vstack([np.full(nx,spec.top_index**2),epsilon,np.full(nx,spec.bottom_index**2)])
    residual=longitudinal+(dz/dx)**2*(left+right-2*field)+(2*np.pi*dz/wave)**2*medium*field
    return float(np.linalg.norm(residual)/np.linalg.norm(injection))


def read_arrays(output,config,meta):
    if meta.get('config',config)!=config or (meta.get('solver'),meta.get('actual_device'),meta.get('device'))!=('fdfd','CPU','cpu'):
        raise ValueError('FDFD settings or actual solver target differ from the recorded run.')
    if any(meta.get(key)!=value for key,value in field_conventions().items()):
        raise ValueError('FDFD field component, units, boundary conventions or numeric precision differ from scalar TE.')
    seconds = meta.get('total_seconds')
    timings = meta.get('timings')
    if (type(seconds) not in (int, float) or not np.isfinite(seconds) or seconds < 0
            or not isinstance(timings, dict) or 'cuda_event_elapsed_seconds' not in timings
            or timings['cuda_event_elapsed_seconds'] is not None
            or type(timings.get('synchronized_solver_wall_s')) not in (int, float)
            or timings['synchronized_solver_wall_s'] != seconds):
        raise ValueError('FDFD CPU timing must record the measured nonnegative wall time and an empty CUDA event.')
    spec=native_cell(config);x,z,eps=material_grid(spec);nz,nx=eps.shape;ns=len(spec.wavelength_um)
    if (meta.get('grid_shape')!=[nz,nx] or meta.get('cell_pitch_um')!=spec.layout()['cell_pitch_um'] or
        meta.get('field_wavelength_index')!=spec.field_wavelength_index or meta.get('relative_residual_limit')!=RESIDUAL_LIMIT or
        meta.get('flux_imbalance_limit')!=FLUX_LIMIT or meta.get('reference_planes')!={'front_depth_um':0.,'rear_depth_um':sum(l.thickness_um for l in spec.layers)}):
        raise ValueError('FDFD geometry, reference planes or acceptance limits differ from the input.')
    shapes={'x_um':(nx,),'depth_um':(nz,),'epsilon':(nz,nx),'wavelength_um':(ns,),'orders':(nx,),
            'valid_bin':(ns,),'grid_field':(ns,nz+2,nx),**{k:(ns,nx) for k in ('r','t','power_r','power_t')}}
    with open_artifact(Path(output)/'arrays.npz') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=meta.get('array_sha256'):
            raise ValueError('FDFD numerical archive differs from its recorded checksum.')
        stream.seek(0)
        with np.load(stream,allow_pickle=False) as saved:
            if len(saved.files)!=len(shapes) or set(saved.files)!=set(shapes):
                raise ValueError('Unexpected FDFD numerical array inventory.')
            for key,shape in shapes.items():
                if saved.zip.getinfo(key+'.npy').file_size>np.prod(shape)*16+4096:
                    raise ValueError('Stored FDFD arrays exceed their physical mesh.')
            a={k:saved[k] for k in shapes}
    dtypes={'orders':np.int32,'valid_bin':np.bool_,'grid_field':np.complex128,'r':np.complex128,'t':np.complex128}
    if any(v.shape!=shapes[k] or v.dtype!=dtypes.get(k,np.float64) for k,v in a.items()):
        raise ValueError('FDFD native array shapes or precision differ from the physical mesh.')
    for key,expected in [('x_um',x),('depth_um',z),('epsilon',eps),('wavelength_um',spec.wavelength_um),
                         ('orders',np.arange(-(nx//2),nx-nx//2))]:
        if not np.allclose(a[key],expected,rtol=0,atol=2e-12):
            raise ValueError('Saved FDFD coordinates or physical material map do not match the design.')
    if any(len(meta.get(k,[]))!=ns for k in ('relative_residual','flux_imbalance','reasons')):
        raise ValueError('Every native FDFD wavelength requires a diagnostic record.')
    for j,w in enumerate(spec.wavelength_um):
        field=a['grid_field'][j]
        try:modes=channel_basis(spec,w,x)
        except UnresolvedChannel as exc:
            if (not np.isnan(field.real).all() or not np.isnan(field.imag).all() or meta['reasons'][j]!=str(exc) or
                meta['relative_residual'][j] is not None or meta['flux_imbalance'][j] is not None):
                raise ValueError('A grazing or under-resolved FDFD channel must stay undefined.')
            passed=False
        else:
            if not np.isfinite(field).all():raise ValueError('The resolved FDFD solution contains a nonfinite native field.')
            residual=check_field(spec,w,field,x,eps,modes);observed=exterior(field,modes)
            closure=float(abs(1.-np.sum(observed[2]+observed[3])))
            for key,expected in [('relative_residual',residual),('flux_imbalance',closure)]:
                measured=meta[key][j]
                if (type(measured) not in (float,int) or not np.isfinite(measured) or measured<0
                        or not np.isclose(measured,expected,rtol=5e-6,atol=2e-11)):
                    raise ValueError('Stored FDFD diagnostic differs from the original complex field.')
            passed=residual<=RESIDUAL_LIMIT and closure<=FLUX_LIMIT
            if (meta['reasons'][j] is None)!=passed:raise ValueError('FDFD reason disagrees with recomputed acceptance.')
            if passed:
                for key, propagating in (('power_r', modes['front_prop']), ('power_t', modes['rear_prop'])):
                    power = a[key][j]
                    if not np.isfinite(power).all() or np.any(power < 0) or np.any(power[~propagating] != 0):
                        raise ValueError('Outgoing FDFD powers must be nonnegative and evanescent orders carry zero normal power.')
            if passed and any(not np.allclose(a[k][j],v,rtol=1e-9,atol=1e-11) for k,v in zip(('r','t','power_r','power_t'),observed,strict=True)):
                raise ValueError('Stored FDFD orders do not follow from the exterior electric samples.')
        if bool(a['valid_bin'][j])!=passed:
            raise ValueError('FDFD eligibility mask differs from independent field and flux checks.')
        if not passed:
            for k in ('r','t','power_r','power_t'):
                v=a[k][j]
                if not np.isnan(v.real).all() or (np.iscomplexobj(v) and not np.isnan(v.imag).all()):
                    raise ValueError('Unqualified FDFD order data must remain undefined.')
    return a


def response(output,expected_config=None):
    with open_artifact(Path(output)/'metadata.json') as stream:meta=json.load(stream)
    cfg=meta['config']
    if expected_config is not None and expected_config!=cfg:raise ValueError('The project and numerical snapshot disagree.')
    a=read_arrays(output,cfg,meta);samples=[]
    for j,w in enumerate(a['wavelength_um']):
        row={'wavelength_um':float(w),'valid':bool(a['valid_bin'][j]),'reason':meta['reasons'][j]}
        if row['valid']:
            for k in ('r','t'):
                coef=a[k][j];p=a['power_'+k][j]
                row.update({k+'_real':coef.real.tolist(),k+'_imag':coef.imag.tolist(),'order_'+k.upper():p.tolist(),k.upper():float(p.sum())})
            row['continuity_residual']=meta['relative_residual'][j]
        samples.append(row)
    j=cfg['field_wavelength_index'];profile=None
    if a['valid_bin'][j]:
        field=a['grid_field'][j,1:-1]
        profile={'x_um':a['x_um'].tolist(),'depth_um':a['depth_um'].tolist(),'epsilon':a['epsilon'].tolist(),
                 'component':'Ey','real':field.real.tolist(),'imag':field.imag.tolist(),'electric_real':field.real.tolist(),
                 'electric_imag':field.imag.tolist(),'wavelength_um':cfg['wavelength_um'][j]}
    return {'orders':a['orders'].tolist(),'samples':samples,'field':profile,'metadata':meta}
