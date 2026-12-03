"""Locate near-static late fields in signed source, outgoing load, external-PML and interior regions."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from scripts.differential_bend import configuration, inverse_material, terminal_decay
from scripts.differential_bend_residual import RESIDUAL_PROTOCOL


def run(data,angle,method):
    from scripts.curved_ring_coupler import (_ports_runtime,canonical_source_profile,file_sha,fingerprint,
                                             LIGHT,PULSE_END,StageTiming,tempfile_file)
    from scripts.calibrate_layout_ports3d import frame
    started=time.monotonic()
    sign=1 if angle==90 else -1
    c=configuration('lumerical',20,angle,'x','nominal',2)
    g=c['geometry'];r=g['resolution'];dx=1/r
    if method=='continuous':
        g['terminal_end_um']=g['shape'][0]/r
        reference=f'lumerical-r20-{angle}-continuous-null-t2'
    else:
        reference=f'lumerical-r20-{angle}-x-nominal-t2-matched-loss'
    meta=json.loads((data/(reference+'.json')).read_bytes())
    if meta['arrays_sha256']!=file_sha(data/(reference+'.npz')):
        raise ValueError('Native reference changed.')
    dest=data/(reference+'-spatial.json')
    if dest.exists():
        raise FileExistsError(dest)
    jax,jnp,fdtdx,target=_ports_runtime('gpu')
    from fdtdx.core.physics.modes import compute_mode
    from fdtdx.fdtd.forward import forward
    if target.platform!='gpu' or 'NVIDIA' not in target.device_kind:
        raise RuntimeError('Spatial diagnostic requires NVIDIA.')
    pml=round(r*g['pml_um'])
    cfg=fdtdx.SimulationConfig(time=c['duration_um_c']*1e-6/LIGHT,resolution=dx*1e-6,backend='gpu',
                               dtype=jnp.float32,courant_factor=.99)
    size=tuple(g['shape']);key=jax.random.PRNGKey(0)
    volume=fdtdx.SimulationVolume(name='domain',partial_grid_shape=size,material=fdtdx.Material(permittivity=1.44**2))
    bc=fdtdx.BoundaryConfig(**{f'thickness_grid_{s}{a}':pml for s in ('min','max') for a in 'xyz'},
                           **{f'boundary_type_{s}{a}':'pml' for s in ('min','max') for a in 'xyz'})
    bounds,conditions=fdtdx.boundary_objects_from_config(bc,volume)
    port=c['ports'][0];direction='+' if sign==1 else '-'
    wave=fdtdx.WaveCharacter(wavelength=1.55e-6)
    src=fdtdx.ModePlaneSource(name='launch',partial_grid_shape=tuple(port['size']),mode_index=0,filter_pol='te',
        direction=direction,wave_character=wave,temporal_profile=fdtdx.GaussianPulseProfile(
            spectral_width=fdtdx.WaveCharacter(frequency=.14*LIGHT*1e6/(2*np.pi)),center_wave=wave),
        switch=fdtdx.OnOffSwitch(end_time=PULSE_END*1e-6/LIGHT))
    pos=port['start'].copy();pos[0]-=sign*round(.5*r)
    conditions=[*conditions,src.set_grid_coordinates(axes=(0,1,2),sides=('-','-','-'),coordinates=tuple(pos))]
    objects,arrays,params,cfg,_=fdtdx.place_objects(object_list=[volume,*bounds.values(),src],
                                                    config=cfg,constraints=conditions,key=key)
    inv=inverse_material(g,c['role'])
    if fingerprint(inv)!=meta['material_sha256']:
        raise ValueError('Spatial fixture material differs from native spectrum.')
    arrays=arrays.aset('inv_permittivities',jax.device_put(inv[[0,4,8]],target))
    del inv
    arrays,objects,_=fdtdx.apply_params(arrays,objects,params,key)
    native=objects['launch']
    e,h,n=compute_mode(frequency=LIGHT/1.55e-6,inv_permittivities=native._inv_permittivity,
        inv_permeabilities=native._inv_permeability,resolution=dx*1e-6,direction=direction,
        mode_index=0,filter_pol='te',dtype=jnp.float32)
    e,h,_=canonical_source_profile(frame(np.asarray(e),0),frame(np.asarray(h),0,axial=True))
    e,h=frame(e,0),frame(h,0,axial=True)
    if fingerprint(np.stack([e,h]))!=meta['source_profile_hash']:
        raise ValueError('Spatial fixture source differs from native spectrum.')
    native=native.aset('_E',jax.device_put(e,target)).aset('_H',jax.device_put(h,target))
    objects=objects.aset('object_list',[native if o.name=='launch' else o for o in objects.object_list])
    dt=cfg.time_step_duration*1e6*LIGHT;stride=max(1,int(.2/dt));chunk=16
    mult_np=terminal_decay(g,dt) if method=='damped' else np.ones((size[0],size[1],1),np.float32)
    damp=jax.device_put(mult_np,target)
    def advance(i,state):
        t,u=forward(state=state,config=cfg,objects=objects,key=key,record_detectors=False,record_boundaries=False,simulate_boundaries=True)
        if method=='damped':
            f=u.fields;u=u.aset('fields',f.aset('E',f.E*damp).aset('H',f.H*damp))
        return t,u
    def block(state):
        return jax.lax.fori_loop(0,stride*chunk,advance,state)
    def sample(i,carry):
        state,es,hs,energy,henergy=carry
        after=jax.lax.fori_loop(0,stride,advance,state)
        f=after[1].fields
        return after,es+f.E,hs+f.H,energy+jnp.sum(f.E**2,axis=0),henergy+jnp.sum(f.H**2,axis=0)
    def late(carry):
        return jax.lax.fori_loop(0,chunk,sample,carry)
    state=(jnp.int32(0),arrays)
    dz=lambda: jnp.zeros(size,dtype=jnp.float32)
    initial_acc=(jnp.zeros((3,*size),jnp.float32),jnp.zeros((3,*size),jnp.float32),dz(),dz())
    batches=cfg.time_steps_total//(stride*chunk)
    late_batches=max(1,int(40/(dt*stride*chunk)))
    timer=StageTiming(target)
    with timer.compile():
        fast=jax.jit(block,donate_argnums=(0,)).lower(state).compile()
        measured=jax.jit(late,donate_argnums=(0,)).lower((state,*initial_acc)).compile()
    timer.begin_steps()
    try:
        for i in range(batches-late_batches):
            with timer.step():
                state=fast(state);jax.block_until_ready(state)
        carry=(state,*initial_acc)
        for _ in range(late_batches):
            with timer.step():
                carry=measured(carry);jax.block_until_ready(carry)
    finally:
        timer.end_steps()
    state,*acc=carry
    num=chunk*late_batches
    es,hs,e2,h2=[np.asarray(x).astype(np.float64)/num for x in acc]
    energy=e2+h2
    dc_e=np.sum(es**2,axis=0);dc_h=np.sum(hs**2,axis=0)
    if not np.isfinite(energy).all():raise ValueError('Nonfinite late field.')
    zones=np.zeros(size,np.uint8)
    inside=tuple(slice(pml,-pml) for _ in size)
    zones[inside]=1
    # Use both hypothetical supports for the null geometry to compare identical physical regions.
    support=terminal_decay(g,dt)<1
    zones[inside]=np.where(np.broadcast_to(support,size)[inside],2,zones[inside])
    p0=[slice(a,a+n) for a,n in zip(pos,port['size'])]
    p0[0]=slice(pos[0]-2,pos[0]+3);zones[tuple(p0)]=3
    names=('external_pml','remaining_interior','terminal_supports_interior','five_cell_source_aperture')
    def get(region):
        total=energy[region].sum()
        return dict(sample_sites=int(np.count_nonzero(region)),fraction_of_total=float(total/energy.sum()),
                    electric_fraction=float(e2[region].sum()/total),mean_field_fraction=float((dc_e[region].sum()+dc_h[region].sum())/total))
    regions={nm:get(zones==i) for i,nm in enumerate(names)}
    native_data=np.load(data/(reference+'.npz'))
    native_end=native_data['field_statistics_step_peak_meansquare'][-1]
    global_end=float(np.mean(np.asarray(state[1].fields.E)**2)+np.mean(np.asarray(state[1].fields.H)**2))
    rel=abs(global_end-native_end[2])/native_end[2]
    count=int(state[0])
    if count!=int(native_end[0]) or rel>1e-4:
        raise ValueError(f'Native final norm disagreement ({rel:.6g}).')
    result=dict(reference=reference,reference_arrays_sha256=meta['arrays_sha256'],
        source_sha256=meta['source_profile_hash'],material_sha256=meta['material_sha256'],protocol_sha256=file_sha(RESIDUAL_PROTOCOL),
        worker_sha256=file_sha(Path(__file__)),worker_wall_s=time.monotonic()-started,energy_scope='Unweighted sum of E and normalized H mean-square in native units.',
        samples=num,sample_dt_um_c=dt*stride,window_um_c=dt*stride*num,regions=regions,whole=get(np.ones(size,bool)),
        peak_mean_square_voxel_index_xyz=[int(x) for x in np.unravel_index(np.argmax(energy),size)],
        final_norm_difference_relative=float(rel),timing=timer.report(shape=size,steps=count,dt_seconds=cfg.time_step_duration,spacing_um=dx,pml_cells=pml))
    with tempfile_file(dest,'w') as out:json.dump(result,out,indent=2,allow_nan=False)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True,type=Path)
    p.add_argument('--angle',choices=(90,270),type=int,required=True);p.add_argument('--method',choices=('continuous','damped'),required=True)
    args=p.parse_args();print(run(args.data,args.angle,args.method)['regions'])
