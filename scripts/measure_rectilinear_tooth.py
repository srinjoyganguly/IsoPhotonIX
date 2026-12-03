"""Metric-aware FDTDX 0.6.3 scattering of one physical grating tooth, with matched native E/H planes."""
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import time

import numpy as np

C = 299792458.
ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'docs/verification/finite-fiber-rectilinear-protocol.json'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def edges(cuts, steps):
    chunks = []
    for lo, hi, step in zip(cuts[:-1], cuts[1:], steps, strict=True):
        n = math.ceil((hi-lo)/step - 1e-8)
        chunks.append(np.linspace(lo,hi,n,endpoint=False))
    return np.r_[np.concatenate(chunks), cuts[-1]]


def metrics(nm):
    fine = nm / 1000
    x = edges([-.31,-.248,.248,.31], [fine]*3)
    y = np.linspace(-.12,.12,5)
    cuts = [-3.6,-2.88,-2.55,-2.,-.12,0.,.10,.26,.42,.68,1.29,1.85,2.88,3.6]
    exterior = .025 if nm==20 else .02
    z = edges(cuts,[exterior]*4+[fine]*4+[exterior]*5)
    return x,y,z


def footprints(axis_edges, at_lower_edge):
    if not at_lower_edge:
        return axis_edges[:-1],axis_edges[1:]
    centers = (axis_edges[:-1]+axis_edges[1:])/2
    return np.r_[axis_edges[0]-(centers[0]-axis_edges[0]),centers[:-1]],centers


def fraction(lo,hi,left,right):
    return np.maximum(0., np.minimum(hi,right)-np.maximum(lo,left))/(hi-lo)


def inverse_epsilon(x,y,z,case):
    out=[]
    for component in range(3):
        xl,xr = footprints(x,component!=0)
        zl,zr = footprints(z,component!=2)
        if case=='air':
            ep=np.ones((len(x)-1,len(z)-1))
        elif case=='flat':
            ep=np.broadcast_to(1+(3.47**2-1)*fraction(zl,zr,-np.inf,0), (len(x)-1,len(z)-1))
        else:
            oxide=1.44**2
            ep=1+(oxide-1)*fraction(zl,zr,-np.inf,.68)+(3.47**2-oxide)*fraction(zl,zr,-np.inf,-2.)
            ridge=fraction(xl,xr,-.248,.248)
            ep=ep[None,:]+(3.47**2-oxide)*(fraction(zl,zr,0,.10)[None,:]+ridge[:,None]*fraction(zl,zr,.10,.26)[None,:])
        out.append(np.broadcast_to((1/ep)[:,None,:],(len(x)-1,len(y)-1,len(z)-1)))
    return np.array(out,dtype=np.float32)


def stage(wavelength, nm, case, angle, device, folder, postpulse=(120,240)):
    import fdtdx
    import jax
    import jax.numpy as jnp
    from fdtdx.fdtd.forward import forward
    from fdtdx.objects.object import RealCoordinateConstraint
    from scripts.gpu_timing import StageTiming

    if importlib.metadata.version('fdtdx')!='0.6.3' or not hasattr(fdtdx,'RectilinearGrid'):
        raise RuntimeError('This control requires the official FDTDX 0.6.3 rectilinear grid implementation.')
    target=jax.devices(device)[0]
    if target.platform!=device:
        raise RuntimeError('The selected FDTDX target is unavailable.')
    folder.mkdir(exist_ok=True,parents=True)
    name=f'{case}-{angle:g}deg-{nm}nm-w{round(wavelength*1000)}-t{postpulse[-1]}-{device}'
    raw,meta=folder/(name+'.npz'),folder/(name+'.json')
    identity=dict(protocol_sha256=digest(PROTOCOL.read_bytes()),worker_sha256=digest(Path(__file__).read_bytes()),
                  wavelength_um=wavelength,angle_degrees=angle,target=device,mesh_nm=nm,case=case)
    if meta.exists():
        row=json.loads(meta.read_bytes())
        if row['identity']!=identity or digest(raw.read_bytes())!=row['raw_sha256']:
            raise ValueError('A previous native acquisition has different source or contents: '+name)
        return row,raw
    x,y,z=metrics(nm)
    shape=tuple(len(a)-1 for a in (x,y,z))
    m=tuple(jax.device_put(np.asarray(a*1e-6,dtype=np.float32),target) for a in (x,y,z))
    box=fdtdx.RectilinearGrid(x_edges=m[0],y_edges=m[1],z_edges=m[2])
    frequency=C/(wavelength*1e-6)
    bandwidth=.18*frequency
    t_off=12/(2*np.pi*bandwidth)
    t_stop=t_off+postpulse[-1]*1e-6/C
    cfg=fdtdx.SimulationConfig(time=t_stop,grid=box,backend=device,dtype=jnp.float32,
                               use_complex_fields=bool(angle),courant_factor=.96)
    if cfg.backend!=device:
        raise RuntimeError('The native configuration did not retain the explicit execution device.')
    wave=fdtdx.WaveCharacter(frequency=frequency)
    block=fdtdx.SimulationVolume(name='domain',partial_grid_shape=shape,material=fdtdx.Material(permittivity=1.))
    z_l=int(np.argmin(abs(z+2.88))); z_r=len(z)-1-int(np.argmin(abs(z-2.88)))
    kx=2*np.pi/(wavelength*1e-6)*np.sin(np.deg2rad(angle))
    opts={f'boundary_type_{s}{a}':('pml' if a=='z' else 'bloch' if a=='x' and angle else 'periodic') for a in 'xyz' for s in ('min','max')}
    opts.update(thickness_grid_minz=z_l,thickness_grid_maxz=z_r,bloch_vector=(float(kx),0.,0.))
    bounds,cons=fdtdx.boundary_objects_from_config(fdtdx.BoundaryConfig(**opts),block)
    objects=[block,*bounds.values()]
    constraints=list(cons)
    def plane(obj,at):
        objects.append(obj)
        i=int(np.argmin(abs(z[:-1]-at)))
        constraints.append(RealCoordinateConstraint(object=obj.name,axes=(0,1,2),sides=('-','-','-'),
                              coordinates=(float(x[0]*1e-6),float(y[0]*1e-6),float(z[i]*1e-6))))
        return i
    sheet=fdtdx.UniformPlaneSource(name='source',partial_grid_shape=(*shape[:2],1),direction='-',
        fixed_E_polarization_vector=(0.,1.,0.),normalize_by_energy=False,azimuth_angle=angle,
        wave_character=wave,temporal_profile=fdtdx.GaussianPulseProfile(spectral_width=fdtdx.WaveCharacter(frequency=bandwidth),center_wave=wave),
        switch=fdtdx.OnOffSwitch(end_time=t_off))
    plane(sheet,1.85)
    iz=[]
    for role,level in [('upper',1.29),('lower',-2.55)]:
        detector=fdtdx.PhasorDetector(name=role,partial_grid_shape=(*shape[:2],1),wave_characters=(wave,),
                                      scaling_mode='pulse',exact_interpolation=True)
        iz.append(plane(detector,level))
    key=jax.random.PRNGKey(0)
    native,arrays,params,cfg,_=fdtdx.place_objects(object_list=objects,config=cfg,constraints=constraints,key=key)
    eps=inverse_epsilon(x,y,z,case)
    arrays=arrays.aset('inv_permittivities',jax.device_put(eps,target))
    arrays,native,_=fdtdx.apply_params(arrays,native,params,key)
    if arrays.fields.E.device!=target or not np.array_equal(np.asarray(arrays.inv_permittivities),eps):
        raise ValueError('Native target or sampled permittivity differs from registered inputs.')
    state=(jnp.array(0,dtype=jnp.int32),arrays)
    def evolve(st,last):
        return jax.lax.while_loop(lambda s:s[0]<last,
           lambda s:forward(s,cfg,native,key,record_detectors=True,record_boundaries=False,simulate_boundaries=True),st)
    started=time.monotonic()
    timer=StageTiming(target)
    with timer.compile():
        stepper=jax.jit(evolve,donate_argnums=(0,)).lower(state,jnp.array(1,dtype=jnp.int32)).compile()
    samples=[];timing=[]
    timer.begin_steps()
    for window in postpulse:
        last=min(cfg.time_steps_total,round((t_off+window*1e-6/C)/cfg.time_step_duration))
        with timer.step():
            state=stepper(state,jnp.asarray(last,dtype=jnp.int32))
            jax.block_until_ready(state)
        field=np.stack([np.asarray(state[1].detector_states[role]['phasor'])[0,0,:,:,:,0] for role in ('upper','lower')])
        if not np.isfinite(field).all() or not np.any(field):
            raise ValueError('Native detector fields are zero or nonfinite.')
        samples.append(field);timing.append(int(state[0]))
    timer.end_steps()
    # Report the complete realized nonuniform grid separately from the minimum characteristic spacing.
    perf=timer.report(shape=shape,steps=timing[-1],dt_seconds=cfg.time_step_duration,spacing_um=min(np.diff(z).min(),np.diff(x).min()),pml_cells=z_l)
    if raw.exists():
        raise FileExistsError(raw)
    np.savez_compressed(raw,edges_x_um=x,edges_y_um=y,edges_z_um=z,plane_indices=iz,fields=samples,steps=timing)
    record=dict(identity=identity,raw_sha256=digest(raw.read_bytes()),epsilon_sha256=digest(eps.tobytes()),
                actual_device=str(target),device_kind=target.device_kind,shape=shape,native_steps=timing,
                bounds_z_um=[z[0],z[-1]],plane_lower_edges_um=z[iz].tolist(),postpulse_um_c=list(postpulse),
                dt_seconds=cfg.time_step_duration,fdtdx_version=importlib.metadata.version('fdtdx'),
                jax_version=jax.__version__,wall_through_steps_s=time.monotonic()-started,performance=perf)
    with meta.open('x') as fp:
        json.dump(record,fp,indent=2,allow_nan=False)
        fp.write('\n')
    print(name,shape,timing,record['wall_through_steps_s'],flush=True)
    return record,raw


def powers(reference,device):
    with np.load(reference) as r,np.load(device) as d:
        for axis in 'xyz':
            np.testing.assert_array_equal(r[f'edges_{axis}_um'],d[f'edges_{axis}_um'])
        area=np.diff(r['edges_x_um'])[:,None]*np.diff(r['edges_y_um'])[None,:]
        inc=np.asarray(r['fields'],dtype=np.complex128)
        obj=np.asarray(d['fields'],dtype=np.complex128)
    def flux(v):
        return .5*np.sum((v[:,0]*v[:,4].conj()-v[:,1]*v[:,3].conj()).real*area[None,:,:],axis=(1,2))
    denom=-flux(inc[:,0])
    if not np.isfinite(denom).all() or np.min(denom)<=0:
        raise ValueError('The incident native Poynting flux did not point downward.')
    R=flux(obj[:,0]-inc[:,0])/denom
    T=-flux(obj[:,1])/denom
    return dict(signed_R_T=np.stack([R,T],axis=1).tolist(),closure=(R+T-1).tolist(),
                air_flux_ratio=(-flux(inc[:,1])/denom).tolist(),time_difference=(np.array([R[-1]-R[0],T[-1]-T[0]])).tolist())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',required=True,choices=['cpu','gpu'])
    p.add_argument('--wave',type=float,required=True,choices=[1.5,1.55,1.6])
    p.add_argument('--mesh-nm',type=int,required=True,choices=(10,20))
    p.add_argument('--case',required=True,choices=('flat','tooth'))
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--postpulse',default=240,type=int,choices=[240,480])
    a=p.parse_args();angle=0. if a.case=='flat' else 14.5
    windows=(a.postpulse//2,a.postpulse)
    ref,rf=stage(a.wave,a.mesh_nm,'air',angle,a.device,a.output,windows)
    obj,of=stage(a.wave,a.mesh_nm,a.case,angle,a.device,a.output,windows)
    print(json.dumps(powers(rf,of)),flush=True)
