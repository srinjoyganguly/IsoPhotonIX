"""Acquire and independently re-check measured capacitance and its physical field arrays."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .archive_io import open_artifact
from .electrostatic_model import physical
from .electrostatic_solver import EPSILON_0_F_PER_M, prepare_electrostatic, solve_electrostatic

FIELDS = {'potential_V':'V', 'Ey_V_per_m':'V/m', 'Ez_V_per_m':'V/m', 'epsilon_r':'1'}
SCOPE = 'Static perfect full-width top/bottom electrodes, insulating y sides and x-invariant scalar dielectrics. Capacitance and energy are per metre of x extrusion.'


def acquire(config,directory):
    summary, arrays = solve_electrostatic(physical(config))
    path=Path(directory)/'arrays.npz'
    with path.open('xb') as stream:
        np.savez_compressed(stream,**arrays)
    with path.open('rb') as stream:
        checksum=hashlib.file_digest(stream,'sha256').hexdigest()
    return dict(solver='electrostatic-fvm',device='cpu',actual_device='CPU / SciPy sparse direct',
                versions={'numpy':summary['numpy'],'scipy':summary['scipy']},timings={
                'linear_solve_seconds':summary['linear_solve_seconds'],'native_wall_seconds':summary['wall_seconds']},
                total_seconds=summary['wall_seconds'],capacitance=summary,array_sha256=checksum,
                precision='float64',field_component='potential',field_units='V',scope=SCOPE,
                boundaries={'bottom':'fixed potential','top':'fixed potential','sides':'zero normal displacement'},
                source={'bottom_V':config['bottom_V'],'top_V':config['top_V']})


def read_arrays(directory,config,meta):
    spec=physical(config)
    eps,controls=prepare_electrostatic(spec)
    nz,ny=eps.shape
    if (meta.get('config')!=config or meta.get('solver')!='electrostatic-fvm' or meta.get('device')!='cpu'
            or meta.get('actual_device')!='CPU / SciPy sparse direct'):
        raise ValueError('Electrostatic acquisition, settings and selected native target differ.')
    if (config.get('schema_version'),config.get('study_type'),config.get('solver'),config.get('device')) != (15,'electrostatic-capacitance','electrostatic-fvm','cpu'):
        raise ValueError('The recorded electrical study identity differs from its physical model.')
    if (meta.get('requested_device','cpu') != 'cpu' or meta.get('requested_solver','electrostatic-fvm') != 'electrostatic-fvm'
            or meta.get('precision') != 'float64' or meta.get('field_units') != 'V' or meta.get('field_component') != 'potential'
            or meta.get('source') != {k:config[k] for k in ('top_V','bottom_V')}
            or meta.get('boundaries') != {'bottom':'fixed potential','top':'fixed potential','sides':'zero normal displacement'}):
        raise ValueError('Recorded target, excitation, boundaries or field units disagree with the electrostatic study.')
    with open_artifact(Path(directory)/'arrays.npz') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=meta['array_sha256']:
            raise ValueError('Electrostatic archive checksum differs.')
        stream.seek(0)
        with np.load(stream,allow_pickle=False) as data:
            arrays={k:data[k] for k in data.files}
    shapes={**{k:(nz,ny) for k in FIELDS},'y_um':(ny,),'z_um':(nz,),
            'Dy_faces_C_per_m2':(nz,ny+1),'Dz_faces_C_per_m2':(nz+1,ny)}
    if set(arrays)!=set(shapes) or any(a.dtype!=np.float64 or a.shape!=shapes[k] or not np.isfinite(a).all()
                                        for k,a in arrays.items()):
        raise ValueError('Electrostatic coordinates or fields have an invalid shape, precision or sample.')
    dy=controls['width_um']/ny; dz=controls['height_um']/nz
    if (not np.allclose(arrays['y_um'],-controls['width_um']/2+(np.arange(ny)+.5)*dy,rtol=0,atol=1e-12)
            or not np.allclose(arrays['z_um'],(np.arange(nz)+.5)*dz,rtol=0,atol=1e-12)
            or not np.array_equal(arrays['epsilon_r'],eps)):
        raise ValueError('Stored sample coordinates or static permittivities differ from the design.')
    v=arrays['potential_V']; flux_y=arrays['Dy_faces_C_per_m2']; flux_z=arrays['Dz_faces_C_per_m2']
    bottom=controls['bottom_V'];top=controls['top_V'];bias=top-bottom
    # Recover face D directly from voltage drops and the series impedance of the two half-cells.
    raw_y=-2*EPSILON_0_F_PER_M*np.diff(v,axis=1)/(dy*1e-6*(1/eps[:,:-1]+1/eps[:,1:]))
    raw_z=-2*EPSILON_0_F_PER_M*np.diff(v,axis=0)/(dz*1e-6*(1/eps[:-1]+1/eps[1:]))
    low=-2*EPSILON_0_F_PER_M*eps[0]*(v[0]-bottom)/(dz*1e-6)
    high=-2*EPSILON_0_F_PER_M*eps[-1]*(top-v[-1])/(dz*1e-6)
    expected_y=np.pad(raw_y,((0,0),(1,1)))
    expected_z=np.vstack([low,raw_z,high])
    dscale=EPSILON_0_F_PER_M*eps.max()*abs(bias)/(dz*1e-6)
    roundoff=32*np.finfo(float).eps*max(abs(top),abs(bottom),abs(bias))/abs(bias)
    if not all(np.allclose(x,y,rtol=1e-9,atol=dscale*(1e-11+roundoff)*max(1,dz/dy)) for x,y in
               ((flux_y,expected_y),(flux_z,expected_z))):
        raise ValueError('Recorded displacement flux disagrees with the physical potential gradients.')
    if not all(np.allclose(a,b,rtol=1e-10,atol=1e-9*abs(bias)/(dz*1e-6)) for a,b in
               ((arrays['Ey_V_per_m'],(flux_y[:,:-1]+flux_y[:,1:])/(2*EPSILON_0_F_PER_M*eps)),
                (arrays['Ez_V_per_m'],(flux_z[:-1]+flux_z[1:])/(2*EPSILON_0_F_PER_M*eps)))):
        raise ValueError('Electric and displacement fields disagree.')
    dy_m=dy*1e-6; dz_m=dz*1e-6
    q0=dy_m*flux_z[0].sum();q1=-dy_m*flux_z[-1].sum()
    net=np.diff(flux_y,axis=1)*dz_m+np.diff(flux_z,axis=0)*dy_m
    # Reconstruct edge energy from D and the two half-cell series impedances.
    # This avoids cancellation in the absolute potential when the voltage bias is tiny.
    gy=2*(dz_m/dy_m)/(1/eps[:,:-1]+1/eps[:,1:])
    gz=2*(dy_m/dz_m)/(1/eps[:-1]+1/eps[1:])
    gb=2*eps[0]*dy_m/dz_m
    gt=2*eps[-1]*dy_m/dz_m
    flux_scale=EPSILON_0_F_PER_M*bias
    fy=flux_y*dz_m/flux_scale
    fz=flux_z*dy_m/flux_scale
    c_energy=EPSILON_0_F_PER_M*(np.sum(fy[:,1:-1]**2/gy)+np.sum(fz[1:-1]**2/gz)
                                    +np.sum(fz[0]**2/gb)+np.sum(fz[-1]**2/gt))
    energy=.5*c_energy*bias**2
    scalars=meta['capacitance']
    if (scalars.get('array_order') != 'z,y' or scalars.get('cells') != ny*nz
            or scalars.get('ny') != ny or scalars.get('nz') != nz
            or scalars.get('dy_um') != dy or scalars.get('dz_um') != dz
            or scalars.get('epsilon_0_F_per_m') != EPSILON_0_F_PER_M):
        raise ValueError('Saved metre units, material constant or mesh dimensions disagree with the actual samples.')
    checks={'bottom_charge_C_per_m':q0,'top_charge_C_per_m':q1,'capacitance_F_per_m':(q1-q0)/(2*bias),
            'capacitance_energy_F_per_m':2*energy/bias**2,'energy_J_per_m':energy}
    if (any(not np.isclose(scalars[k],val,rtol=1e-8,atol=0) for k,val in checks.items())
            or max(abs(net).max(),abs(q0+q1))>1e-8*max(abs(q0),abs(q1))
            or energy<=0 or not np.isclose(checks['capacitance_F_per_m'],checks['capacitance_energy_F_per_m'],rtol=1e-8,atol=0)):
        raise ValueError('Stored capacitance, Gauss balance or electric energy disagrees with the measured arrays.')
    diag=np.zeros_like(eps)
    diag[:,:-1]+=gy;diag[:,1:]+=gy
    diag[:-1]+=gz;diag[1:]+=gz
    diag[0]+=gb;diag[-1]+=gt
    node=np.diff(fy,axis=1)+np.diff(fz,axis=0)
    diagnostics={
        'charge_imbalance_relative':abs(q0+q1)/max(abs(q0),abs(q1)),
        'capacitance_difference_relative':abs(checks['capacitance_F_per_m']-c_energy)/c_energy,
        'gauss_residual_relative':np.max(abs(node))/(eps.max()*(dz_m/dy_m+dy_m/dz_m)),
        'cell_residual_relative_to_local_diagonal':np.max(abs(node)/diag),
        'max_cell_net_flux_C_per_m':np.max(abs(net)),
    }
    # Reordering differences and scaling face charges introduces a few ulps.
    # Use the measured local face flux scale for the dimensional C/m residual.
    relative_floor=64*np.finfo(float).eps
    absolute_floor=relative_floor*max(np.max(abs(flux_y))*dz_m,np.max(abs(flux_z))*dy_m)
    for name,measured in diagnostics.items():
        reported=scalars.get(name)
        dimensional=name=='max_cell_net_flux_C_per_m'
        if (type(reported) not in (float,int) or not np.isfinite(reported) or reported<0
                or (not dimensional and reported>1e-8)
                or not np.isclose(reported,measured,rtol=1e-8,atol=absolute_floor if dimensional else relative_floor)):
            raise ValueError('Saved conservation diagnostics disagree with the measured displacement flux.')
    return arrays


def response(directory,field='potential_V',samples=128,*,expected_config=None):
    if field not in FIELDS or type(samples) is not int or not 8<=samples<=512:
        raise ValueError('Choose potential, signed electric field or relative permittivity and 8–512 display samples.')
    directory=Path(directory)
    with open_artifact(directory/'metadata.json') as stream:meta=json.load(stream)
    with open_artifact(directory/'config.json') as stream:config=json.load(stream)
    if expected_config is not None and config != expected_config:
        raise ValueError('Saved cross section differs from the selected acquisition.')
    data=read_arrays(directory,config,meta)
    def indices(n):
        return np.rint(np.linspace(0,n-1,min(samples,n))).astype(int)
    iy=indices(config['ny']); iz=indices(config['nz'])
    plane=data[field][np.ix_(iz,iy)]
    return dict(field=field,units=FIELDS[field],values=plane.tolist(),y_um=data['y_um'][iy].tolist(),
                z_um=data['z_um'][iz].tolist(),native_shape=list(data[field].shape),range=[float(data[field].min()),float(data[field].max())],
                summary=meta['capacitance'],scope=meta['scope'],array_sha256=meta['array_sha256'],actual_device=meta['actual_device'])
