"""Propagate exact discrete traveling waves with FDTDX CPU and measure them with the ring observer."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import time
import numpy as np

from scripts.loaded_ring_direction import FRACTIONS,SurfaceDFT
from scripts.loaded_ring_direction_analysis import direction_result,norm_flux
from scripts.loaded_ring_x_registration import digest

PROTOCOL=Path('docs/verification/loaded-ring-direction-cpu-protocol.json')


def run(out,raw_dir):
    import fdtdx
    import jax
    import jax.numpy as jnp
    from fdtdx.core.physics.curl import interpolate_fields
    from fdtdx.fdtd.forward import forward
    started=time.monotonic()
    if jax.default_backend()!='cpu':raise ValueError('Run this independent control on the CPU.')
    dx=.05;n=2.;shape=(12,48,12);steps=192;light=299792458.
    sim=fdtdx.SimulationConfig(time=200e-15,resolution=dx*1e-6,backend='cpu',dtype=jnp.float32,courant_factor=.99)
    volume=fdtdx.SimulationVolume(name='domain',partial_grid_shape=shape,material=fdtdx.Material(permittivity=n**2))
    boundaries=fdtdx.BoundaryConfig(**{f'boundary_type_{side}{axis}':'periodic' for side in ('min','max') for axis in 'xyz'},
                                    **{f'thickness_grid_{side}{axis}':1 for side in ('min','max') for axis in 'xyz'})
    bounds,cons=fdtdx.boundary_objects_from_config(boundaries,volume);key=jax.random.PRNGKey(0)
    objects,arrays,params,sim,_=fdtdx.place_objects(object_list=[volume,*bounds.values()],constraints=cons,config=sim,key=key)
    arrays,objects,_=fdtdx.apply_params(arrays,objects,params,key)
    if not np.allclose(np.asarray(arrays.inv_permittivities),1/n**2):raise ValueError('Native material differs.')
    dt=sim.time_step_duration*light*1e6
    k=2*np.pi*3/(shape[1]*dx)
    omega=2*np.arcsin(dt/(dx*n)*np.sin(k*dx/2))/dt
    wavelength=2*np.pi/omega
    yy=np.array([19,24,29])
    ports=[dict(start=[2,int(j),2],size=[8,1,8]) for j in yy]
    obs=SurfaceDFT(ports,[wavelength],dx=dx)
    def step(state,_):
        nxt=forward(state=state,config=sim,objects=objects,key=key,record_detectors=False,record_boundaries=False,simulate_boundaries=True)
        readout=obs.sample(nxt[1].fields,state[1].fields,interpolate_fields,jnp)
        return nxt,readout
    def evolve(state):return jax.lax.scan(step,state,None,length=steps)
    base=(jnp.int32(0),arrays);t=time.monotonic();compiled=jax.jit(evolve).lower(base).compile();compile_s=time.monotonic()-t
    measured=[];records=[]
    grid=np.arange(shape[1])[None,:,None]*dx
    tseries=dt*np.arange(1,steps+1);cross=dx**2*8**2
    for name,co in [('positive',(1.,0.)),('negative',(0.,1.)),('mixture',(1.,.35))]:
        e,h=(np.zeros((3,*shape),np.float32) for _ in range(2))
        predicted=np.zeros((steps,3,4))
        for sign,amp in zip((1,-1),co):
            e[0]+=amp*np.cos(sign*k*grid)
            h[2]-=amp*sign*n*np.cos(sign*k*(grid+dx/2)-omega*dt/2)
            analytic=amp*np.cos(sign*k*dx*yy[None,:]-omega*tseries[:,None])
            predicted[:,:,0]+=analytic
            predicted[:,:,3]-=sign*n*np.cos(k*dx/2)*np.cos(omega*dt/2)*analytic
        state=arrays.aset('fields',arrays.fields.aset('E',jnp.asarray(e)).aset('H',jnp.asarray(h)))
        t=time.monotonic();final,field=compiled((base[0],state));jax.block_until_ready((final,field));wall=time.monotonic()-t
        obs.start(dt,steps)
        for block in np.array_split(np.asarray(field),13):obs.accumulate(block)
        result=obs.arrays()['surface_EH_y'][:,0];measured.append(result)
        errors=[];flux_errors=[];signed=[]
        for fraction,row in zip(FRACTIONS,result):
            cut=int(fraction*steps)
            expected=dt*np.einsum('t,tyc->yc',np.exp(1j*omega*tseries[:cut]),predicted[:cut])
            relative=np.linalg.norm(row-expected[:,:,None,None])/np.linalg.norm(np.broadcast_to(expected[:,:,None,None],row.shape))
            errors.append(float(relative))
            for local,p in zip(row,expected):
                expected_flux=.5*cross*np.real(p[1]*p[2].conj()-p[0]*p[3].conj())
                actual=norm_flux(local);signed.append(float(actual))
                flux_errors.append(float(abs(actual-expected_flux)/abs(expected_flux)))
        records.append(dict(case=name,native_step_s=wall,max_relative_field_error=max(errors),
                max_relative_signed_flux_error=max(flux_errors),signed_flux_range=[min(signed),max(signed)]))
    target=.35**2/(1+.35**2);fits=[]
    for wi in range(3):
        f,r,d=[m[wi] for m in measured]
        data=direction_result(d,f,r);p=data['power_plus_minus']
        fits.append(dict(estimated_counter_share=float(p[1]/sum(p)),expected_counter_share=target,
                         heldout_complex_field_error=float(data['heldout_field_error'])))
    checks=dict(sign=bool(records[0]['signed_flux_range'][0]>0 and records[1]['signed_flux_range'][1]<0),
              field=all(r['max_relative_field_error']<1e-4 for r in records),
              flux=all(r['max_relative_signed_flux_error']<1e-4 for r in records),
              counter_and_heldout=all(abs(r['estimated_counter_share']-target)<1e-4 and r['heldout_complex_field_error']<1e-4 for r in fits))
    raw_dir.mkdir(parents=True,exist_ok=True)
    raw=raw_dir/'periodic-native-field-limit.npz'
    if raw.exists():
        with np.load(raw,allow_pickle=False) as z:
            if not np.array_equal(z['measured'],measured):raise ValueError('Prior signed native samples disagree.')
    else:
        np.savez_compressed(raw,measured=np.asarray(measured),windows=FRACTIONS,planes_y_um=dx*yy,
                            waves_um=np.asarray([wavelength]),channels=np.array(['Ex','Ez','Hx','Hz']))
    result=dict(raw=dict(name=raw.name,sha256=digest(raw),bytes=raw.stat().st_size),protocol_sha256=digest(PROTOCOL),code_sha256=digest(__file__),solver='FDTDX CPU',
               versions={k:importlib.metadata.version(k) for k in ('fdtdx','jax','jaxlib','numpy')},
               grid=shape,steps_per_case=steps,cells=int(np.prod(shape)),dt_um_c=dt,
               discrete_vacuum_wavelength_um=float(wavelength),index=n,compile_s=compile_s,
               total_wall_s=time.monotonic()-started,native_cases=records,independent_mixture_checks=fits,gates=checks)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(checks)
    if not all(checks.values()):raise ValueError('Native homogeneous direction control failed; see the preserved result.')


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('--output',type=Path,required=True)
    arg.add_argument('--data',type=Path,required=True);args=arg.parse_args();run(args.output,args.data)
