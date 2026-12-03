"""Acquire native finite TE coupon fields on the explicitly selected NVIDIA worker."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from scripts.grating_xz_geometry import CASES,DX,PROTOCOL,WAVES,component_section,inverse,planes,settings


def file_sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def array_sha(a):
    a=np.ascontiguousarray(a)
    h=hashlib.sha256(str((a.shape,a.dtype.str)).encode());h.update(a.view(np.uint8));return h.hexdigest()


def independent_neff(eps):
    from scipy.linalg import eigh_tridiagonal
    ans=[]
    for wave in WAVES:
        k=2*np.pi/wave
        values=eigh_tridiagonal(k*k*eps-2/DX**2,np.full(len(eps)-1,1/DX**2),
                               eigvals_only=True,select='i',select_range=(len(eps)-1,len(eps)-1))
        ans.append(float(np.sqrt(values[0])/k))
    return ans


def y_variation(a):
    return float(np.linalg.norm(a-np.mean(a,axis=-2,keepdims=True))/max(np.linalg.norm(a),1e-300))


def periodic_y_basis(raw_e,raw_h,neff,waves,dt_seconds):
    """Use a true periodic-y halo and the finite-z aperture on the native Ez Yee point."""
    from backend.adapters.fdtdx_ports3d_adapter import collocate_mode
    ec=[];hc=[]
    for e,h,n,w in zip(raw_e,raw_h,neff,waves):
        iy=np.r_[-1,np.arange(e.shape[-2]),0]
        eh=np.take(e,iy,axis=-2);hh=np.take(h,iy,axis=-2)
        electric,magnetic=collocate_mode(eh,hh,2*np.pi*n*DX/w,2*np.pi*299792458e6*dt_seconds/w)
        ec.append(electric[:,1:-1]);hc.append(magnetic[:,1:-1])
    return np.stack(ec),np.stack(hc)


def run(case,scale,output):
    from backend.adapters.fdtdx_ports3d_adapter import canonical_source_profile,port_basis
    from backend.adapters.fdtdx_ports_adapter import _ports_runtime
    from scripts.curved_ring_coupler import tempfile_file
    from scripts.gpu_timing import StageTiming
    import importlib.metadata
    wall=time.monotonic()
    g=settings(case,scale);p=planes(g);out=Path(output);out.mkdir(exist_ok=True,parents=True)
    stem=f'{case}-t{scale}';jp=out/(stem+'.json');npz=out/(stem+'.npz')
    sources={file:file_sha(file) for file in ('scripts/grating_xz_geometry.py','scripts/grating_xz_gpu.py',
           'scripts/gpu_timing.py','backend/adapters/fdtdx_ports3d_adapter.py','backend/adapters/fdtdx_ports_adapter.py',PROTOCOL,
           'docs/verification/grating-xz-reference-planes-protocol.json')}
    if jp.exists():
        old=json.loads(jp.read_bytes())
        if old['config']==json.loads(json.dumps(g)) and old['sources']==sources and old['raw_sha256']==file_sha(npz):return old
        raise ValueError('Refusing to overwrite a non-matching scientific checkpoint.')
    if npz.exists():raise FileExistsError('Native field archive without matching receipt: '+str(npz))
    jax,jnp,fdtdx,target=_ports_runtime('gpu')
    if target.platform!='gpu' or 'NVIDIA' not in target.device_kind:raise RuntimeError('CUDA route unavailable.')
    from fdtdx.core.physics.modes import compute_mode
    from fdtdx.fdtd.forward import forward
    C=299792458.
    cfg=fdtdx.SimulationConfig(time=g['duration_um_c']*1e-6/C,resolution=DX*1e-6,backend='gpu',
                               dtype=jnp.float32,courant_factor=.99)
    key=jax.random.PRNGKey(0);shape=tuple(g['shape']);pml=g['pml_cells']
    volume=fdtdx.SimulationVolume(name='volume',partial_grid_shape=shape,material=fdtdx.Material(permittivity=1.))
    bc=fdtdx.BoundaryConfig(**{f'thickness_grid_{s}{a}':pml if a!='y' else 0 for s in ('min','max') for a in 'xyz'},
                           **{f'boundary_type_{s}{a}':'pml' if a!='y' else 'periodic' for s in ('min','max') for a in 'xyz'})
    bounds,constraints=fdtdx.boundary_objects_from_config(bc,volume)
    items=[volume,*bounds.values()];constraints=list(constraints)
    def add(o,start):
        items.append(o);constraints.append(o.set_grid_coordinates(axes=(0,1,2),sides=('-','-','-'),coordinates=tuple(start)))
    wave=fdtdx.WaveCharacter(wavelength=1.55e-6)
    source=fdtdx.ModePlaneSource(name='launch',partial_grid_shape=p['source'][1],mode_index=0,filter_pol='te',
        direction='+',wave_character=wave,temporal_profile=fdtdx.GaussianPulseProfile(
           spectral_width=fdtdx.WaveCharacter(frequency=.14*C*1e6/(2*np.pi)),center_wave=wave),
        switch=fdtdx.OnOffSwitch(end_time=g['source_switch_end_um_c']*1e-6/C))
    add(source,p['source'][0])
    freqs=tuple(fdtdx.WaveCharacter(wavelength=float(w)*1e-6) for w in WAVES)
    for face in ('left','right','bottom','top'):
        start,ext=p[face]
        det=fdtdx.PhasorDetector(name=face,partial_grid_shape=ext,wave_characters=freqs,
                                 scaling_mode='pulse',exact_interpolation=True)
        add(det,start)
    objects,arrays,params,cfg,_=fdtdx.place_objects(object_list=items,config=cfg,constraints=constraints,key=key)
    eps_inv=inverse(g);material_hash=array_sha(eps_inv)
    si_area=[float(component_section(g,axis,return_silicon=True).sum()*DX**2) for axis in range(3)]
    native_eps=jax.device_put(eps_inv,target);arrays=arrays.aset('inv_permittivities',native_eps)
    arrays,objects,_=fdtdx.apply_params(arrays,objects,params,key)
    native=objects['launch']
    e,h,n=compute_mode(frequency=C/1.55e-6,inv_permittivities=native._inv_permittivity,
        inv_permeabilities=native._inv_permeability,resolution=DX*1e-6,direction='+',
        mode_index=0,filter_pol='te',dtype=jnp.float32)
    y_spread=max(y_variation(np.asarray(e)),y_variation(np.asarray(h)))
    if y_spread>.001:raise ValueError('The native slab mode is not invariant across the y period.')
    e,h,_=canonical_source_profile(e,h)
    # The infinite transverse slab is in the invariant TE subspace. Enforce that
    # symmetry only after checking the native source independently resolved it.
    e=np.broadcast_to(e.mean(axis=-2,keepdims=True),e.shape).copy()
    h=np.broadcast_to(h.mean(axis=-2,keepdims=True),h.shape).copy()
    e[[0,2]]=0;h[1]=0
    native=native.aset('_E',jax.device_put(e,target)).aset('_H',jax.device_put(h,target))
    objects=objects.aset('object_list',[native if o.name=='launch' else o for o in objects.object_list])
    mode_data={};mode_info={}
    ap0=p['source'][0][2];nz=p['source'][1][2]
    for side in ('left','right'):
        ix=p[side][0][0]
        ep=native_eps[:,ix:ix+1,:,ap0:ap0+nz]
        basis,info=port_basis(ep,1/WAVES,C*1e6/WAVES,DX,cfg.time_step_duration,1.44,3.47)
        neff=independent_neff(1/eps_inv[1,ix,0,ap0:ap0+nz].astype(float))
        zenergy=np.sum(abs(basis['raw_mode_e'])**2,axis=(1,2,3))
        edge=(zenergy[:,:2].sum(axis=1)+zenergy[:,-2:].sum(axis=1))/zenergy.sum(axis=1)
        mode_data[side+'_mode_e'],mode_data[side+'_mode_h']=periodic_y_basis(
            basis['raw_mode_e'],basis['raw_mode_h'],info['neff_real'],WAVES,cfg.time_step_duration)
        mode_info[side]={'plane_sha256':array_sha(np.asarray(ep)),'neff':info['neff_real'],'independent_neff':neff,
                         'ey_fraction':info['ey_transverse_fraction'],'z_edge_energy_fraction':edge.tolist(),
                         'collocation':'Native Ez-point with wrapped y continuation, finite-z aperture, measured beta and adjacent-H-time factor.',
                         'y_variation':max(y_variation(basis['raw_mode_e']),y_variation(basis['raw_mode_h']))}
    wrapped_boundaries={o.name:dict(type=type(o).__name__,extent=o.grid_shape) for o in objects.object_list
                       if type(o).__name__ in ('PerfectlyMatchedLayer','PeriodicBoundary')}
    del eps_inv
    dt=float(cfg.time_step_duration)*C*1e6
    steps=cfg.time_steps_total;batch=max(1,round(2./dt))
    milestones={round(frac*steps):frac for frac in (.8,.9,1.)}
    stops=sorted(set(range(batch,steps,batch))|set(milestones))
    def evolve(state,count):
        def advance(_,old):
            return forward(state=old,config=cfg,objects=objects,key=key,record_detectors=True,
                           record_boundaries=False,simulate_boundaries=True)
        return jax.lax.fori_loop(0,count,advance,state)
    def norm(e,h):
        return jnp.mean(e*e)+jnp.mean(h*h)
    state=(jnp.int32(0),arrays);timer=StageTiming(target)
    with timer.compile():
        integrate=jax.jit(evolve,donate_argnums=(0,)).lower(state,jnp.int32(batch)).compile()
        statistics=jax.jit(norm).lower(arrays.fields.E,arrays.fields.H).compile()
    snapshots={k:[] for k in ('left','right','bottom','top')};history=[];windows=[]
    failure=None;completed=0
    timer.begin_steps()
    try:
        for stop in stops:
            count=jnp.int32(stop-completed)
            with timer.step():
                state=integrate(state,count);jax.block_until_ready(state)
            completed=stop
            field=state[1].fields
            energy=float(statistics(field.E,field.H))
            if not np.isfinite(energy):raise ValueError(f'Nonfinite native field at step {stop}.')
            history.append(energy)
            if stop in milestones:
                for face in snapshots:
                    values=np.asarray(state[1].detector_states[face]['phasor'][0])
                    if not np.isfinite(values).all():raise ValueError('Nonfinite native face spectrum.')
                    snapshots[face].append(values)
                windows.append((milestones[stop],stop))
    except Exception as exc:
        failure=exc
    finally:timer.end_steps()
    perf=timer.report(shape=shape,steps=completed,dt_seconds=cfg.time_step_duration,spacing_um=DX,pml_cells=pml)
    if failure is not None:
        diagnostic=out/f'{stem}-{perf["acquisition_id"]}.failed.json'
        with diagnostic.open('x') as f:
            json.dump(dict(config=g,reason=str(failure),last_synchronized_step=completed,
                           finite_norms=history,windows=windows,sources=sources,performance=perf,
                           wall_s=time.monotonic()-wall),f,indent=2,allow_nan=False)
        raise failure
    if int(state[0])!=completed or completed!=steps or state[1].fields.E.device!=target or len(windows)!=3:
        raise RuntimeError('Unverified device, step count or timing windows.')
    try:
        allocator_stats=target.memory_stats()
    except (RuntimeError,NotImplementedError):
        allocator_stats=None
    memory={k:int(v) for k,v in (allocator_stats or {}).items()
            if 'bytes' in k and isinstance(v,(int,np.integer))}
    with tempfile_file(npz,'wb') as f:
        np.savez_compressed(f,wavelength_um=WAVES,windows_fraction_and_step=np.array(windows),norm=np.asarray(history),
                            norm_steps=np.asarray(stops),**{k:np.stack(v) for k,v in snapshots.items()},**mode_data)
    report={'schema':1,'config':g,'sources':sources,'versions':{s:importlib.metadata.version(s) for s in ('fdtdx','jax','jaxlib','jax-cuda12-plugin')},
        'source_native_neff':float(np.real(n)),'source_native_y_variation':y_spread,'source_profile_sha256':array_sha(np.stack([e,h])),
        'source_material_sha256':array_sha(np.asarray(native._inv_permittivity)),'material_sha256':material_hash,
        'silicon_area_um2_per_unit_transverse_length_xyz_components':si_area,
        'placed_boundaries':wrapped_boundaries,'ports':mode_info,'contour_um':p['actual_contour_um'],'monitor_aperture_z_um':[-1.25,1.25],
        'time_windows':windows,'residual_field_norm':float(history[-1]/max(history)),'device':str(target),
        'device_kind':target.device_kind,'jax_allocator_byte_counters':memory,
        'memory_scope':'JAX device allocator counters reported after stepping. A missing counter is unavailable. Driver-wide framebuffer usage and per-kernel memory were not measured.',
        'timing_scope':'CUDA events bracket synchronized native Maxwell updates including four multiband phasor detectors. Field-norm reductions, snapshot copies, basis solve, compilation and archive writes are outside those CUDA intervals and included in worker wall time.',
        'performance':perf,'wall_s':time.monotonic()-wall,'raw_sha256':file_sha(npz)}
    with tempfile_file(jp,'w') as f:json.dump(report,f,indent=2,allow_nan=False)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--case',choices=CASES,required=True)
    parser.add_argument('--scale',type=int,choices=(1,2),default=1);parser.add_argument('--output',required=True,type=Path)
    a=parser.parse_args();m=run(a.case,a.scale,a.output);print(m['device_kind'],m['performance'],flush=True)
