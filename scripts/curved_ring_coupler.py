"""Acquire open curved bus/ring and bend modal time traces in the local FDTDX CUDA worker."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from backend.adapters.fdtdx_ports_adapter import _ports_runtime
from backend.adapters.fdtdx_ports3d_adapter import canonical_source_profile, port_basis
from scripts.calibrate_loaded_ring3d import CASES, LIGHT, PULSE_END, fingerprint
from scripts.calibrate_layout_ports3d import frame
from scripts.gpu_timing import StageTiming
from scripts.isolated_ring_bend_material import half_ring_inverse
from scripts.reciprocal_ring_wall import reciprocal_links
from scripts.ring_wall_tensor import forward_lossless_xy

BASIS = np.linspace(1.50, 1.60, 5)
WAVES = np.linspace(1.50, 1.60, 201)
ROLES = ('bus-reference', 'leg-reference', 'bend', 'coupler')
# Pinned before any field run. Fixed physical aperture, time checks, and two mesh checks.
GATES = dict(incident_relative_min=.03, incident_ratio=(.9,1.1), reference_power=(.90,1.10),
             collected_power_max=1.05, modal_edge_max=.05, early_power_change=.02,
             early_absolute_amplitude=.01, resolved_amplitude_min=.02, early_phase_rad=.05,
             mesh_power_change=.02, mesh_phase_rad=.1)
SOURCE_FILES = ['scripts/curved_ring_coupler.py','scripts/isolated_ring_bend_material.py',
                'scripts/reciprocal_ring_wall.py','scripts/ring_wall_tensor.py','scripts/gpu_timing.py',
                'scripts/calibrate_layout_ports3d.py','scripts/calibrate_loaded_ring3d.py',
                'backend/adapters/fdtdx_ports3d_adapter.py','backend/adapters/fdtdx_ports_adapter.py']


def geometry(vendor, resolution):
    if resolution not in (20,24):
        raise ValueError('This experiment is registered at 20 and 24 cells/µm.')
    case=CASES[vendor]
    radius=case['radius']
    bus=-(radius+case['width']+case['gap'])
    plane=4.25 if vendor=='lumerical' else 6.25
    origin=(-plane-2, math.floor((bus-2)*4)/4, -1.75)
    upper=(plane+2, 2.75, 1.75)
    return dict(vendor=vendor,resolution=resolution,origin_um=origin,
                shape=tuple(round((b-a)*resolution) for a,b in zip(origin,upper)),
                radius_um=radius,width_um=case['width'],height_um=case['height'],
                top_index=1. if vendor=='lumerical' else 1.44,substrate_index=1.44,silicon_index=3.48,
                edge_gap_um=case['gap'],bus_center_y_um=bus,bus_plane_um=plane,pml_um=.75,aperture_um=2.)


def ports(g, role, launch):
    r=g['resolution']; radius=g['radius_um']; bus=g['bus_center_y_um']; px=g['bus_plane_um']
    specs={'bus_left':(0,(-px,bus,0),1), 'bus_right':(0,(px,bus,0),-1),
           'leg_left':(1,(-radius,.75,0),-1), 'leg_right':(1,(radius,.75,0),-1),
           'leg_down':(1,(-radius,-.25,0),1)}
    names={'bus-reference':['bus_left','bus_right'],'leg-reference':['leg_left','leg_down'],
           'bend':['leg_left','leg_right'],'coupler':['bus_left','bus_right','leg_left','leg_right']}[role]
    if launch+'_left' not in names: raise ValueError('Launch absent from device.')
    out=[]
    for name in names:
        axis,target,sign=specs[name]
        size=[round(g['aperture_um']*r)]*3; size[axis]=1
        start=[round((v-o)*r)-(n//2 if i!=axis else 0) for i,(v,o,n) in enumerate(zip(target,g['origin_um'],size))]
        actual=[o+(j+(n//2 if i!=axis else 0))/r for i,(o,j,n) in enumerate(zip(g['origin_um'],start,size))]
        if abs(actual[axis]-target[axis])>1e-10:raise ValueError('Unmatched reference plane.')
        out.append(dict(name=name,axis=axis,inward_sign=sign,target_um=target,
                        native_um=actual,start=start,size=size))
    return out


def configuration(vendor,r,role,launch):
    g=geometry(vendor,r)
    # Fixed duration for reference and device. Half-arc group delay plus Gaussian pulse fits before 80%.
    return dict(geometry=g,ports=ports(g,role,launch),launch=launch,role=role,
                duration_um_c=160. if vendor=='lumerical' else 190.,pulse_end_um_c=PULSE_END,
                basis_um=BASIS.tolist(),wavelength_um=WAVES.tolist(),gates=GATES)


def file_sha(path):
    with Path(path).open('rb') as fh:return hashlib.file_digest(fh,'sha256').hexdigest()


def acquire(vendor,r,role,launch,workdir,duration_scale=1):
    if duration_scale not in (1,2):
        raise ValueError("Supported acquisition durations are the registered nominal and doubled windows.")
    config=configuration(vendor,r,role,launch)
    config["duration_um_c"]*=duration_scale
    return acquire_config(config, f'{vendor}-r{r}-{role}-{launch}', workdir, half_ring_inverse)


def acquire_config(config, stem, workdir, material_builder, extra_sources=(), terminal_boundaries=None, terminal_decay=None, waveform_probe=None, field_observer=None):
    """Measure complex modal waves on axis-normal registered planes in one CUDA volume."""
    started=time.monotonic()
    directory=Path(workdir); directory.mkdir(exist_ok=True,parents=True)
    dest=directory/(stem+'.json'); arrays_file=directory/(stem+'.npz')
    config=json.loads(json.dumps(config))
    role,launch=config['role'],config['launch']
    r=config['geometry']['resolution']
    basis_um=np.asarray(config['basis_um'],dtype=float)
    sources={name:file_sha(Path(__file__).resolve().parents[1]/name) for name in (*SOURCE_FILES,*extra_sources)}
    versions={name:importlib.metadata.version(name) for name in ('fdtdx','jax','jaxlib','jax-cuda12-plugin')}
    jax,jnp,fdtdx,target=_ports_runtime('gpu')
    if target.platform!='gpu' or 'NVIDIA' not in target.device_kind:
        raise RuntimeError('This acquisition requires a selected NVIDIA GPU.')
    if dest.exists():
        previous=json.loads(dest.read_text())
        if (previous['config']==config and previous['sources']==sources and previous['versions']==versions and
                previous['device_name']==target.device_kind and previous['arrays_sha256']==file_sha(arrays_file)):
            return previous
        raise ValueError('Refusing to reuse or overwrite a nonmatching acquisition.')
    if arrays_file.exists(): raise FileExistsError('Existing arrays without a receipt. Use a fresh validation directory.')
    from fdtdx.core.physics.modes import compute_mode
    from fdtdx.core.physics.curl import interpolate_fields
    from fdtdx.fdtd.forward import forward
    g=config['geometry']; monitors=config['ports']; shape=tuple(g['shape'])
    source_port=next(p for p in monitors if p['name']==launch+'_left')
    axis,sign=source_port['axis'],source_port['inward_sign']; direction='+' if sign>0 else '-'
    dx=1/r; pml=round(g['pml_um']*r); key=jax.random.PRNGKey(0)
    timer=StageTiming(target)
    sim=fdtdx.SimulationConfig(time=config['duration_um_c']*1e-6/LIGHT,resolution=dx*1e-6,
                               backend='gpu',dtype=jnp.float32,courant_factor=.99)
    volume=fdtdx.SimulationVolume(name='domain',partial_grid_shape=shape,material=fdtdx.Material(permittivity=1.44**2))
    bnd=fdtdx.BoundaryConfig(**{f'thickness_grid_{s}{a}':pml for s in ('min','max') for a in 'xyz'},
                             **{f'boundary_type_{s}{a}':'pml' for s in ('min','max') for a in 'xyz'})
    bounds,constraints=fdtdx.boundary_objects_from_config(bnd,volume)
    terminal_objects = []
    if terminal_boundaries is not None:
        terminal_objects, terminal_constraints = terminal_boundaries(fdtdx, g)
        constraints = [*constraints, *terminal_constraints]
    source_wave=fdtdx.WaveCharacter(wavelength=1.55e-6)
    source=fdtdx.ModePlaneSource(name='launch',partial_grid_shape=tuple(source_port['size']),mode_index=0,
        filter_pol='te',direction=direction,wave_character=source_wave,
        temporal_profile=fdtdx.GaussianPulseProfile(spectral_width=fdtdx.WaveCharacter(frequency=.14*LIGHT*1e6/(2*np.pi)),center_wave=source_wave),
        switch=fdtdx.OnOffSwitch(end_time=config.get('pulse_end_um_c',PULSE_END)*1e-6/LIGHT))
    pos=list(source_port['start']);pos[axis]-=sign*round(.5*r)
    if 'source_grid_start' in config:
        pos=list(config['source_grid_start'])
        if len(pos)!=3 or any(not isinstance(i,int) or i<0 or i+n>m for i,n,m in zip(pos,source_port['size'],shape)):
            raise ValueError('Explicit source aperture lies outside the simulation.')
    constraints=list(constraints)+[source.set_grid_coordinates(axes=(0,1,2),sides=('-','-','-'),coordinates=tuple(pos))]
    objects,arrays,params,sim,_=fdtdx.place_objects(object_list=[volume,*bounds.values(),*terminal_objects,source],
        config=sim,constraints=constraints,key=key)
    inverse=material_builder(g,role)
    material_hash=fingerprint(inverse)
    is_device=role in ('coupler','bend')
    diagonal=jax.device_put(inverse[[0,4,8]],target)
    arrays=arrays.aset('inv_permittivities',diagonal)
    arrays,objects,_=fdtdx.apply_params(arrays,objects,params,key)
    if arrays.fields.E.device!=target:raise RuntimeError('Native field is not on the requested GPU.')
    def slab(start,size):return tuple(slice(j,j+n) for j,n in zip(start,size))
    if np.any(inverse[(np.array([1,3]),*slab(pos,source_port['size']))]):raise ValueError('Launch crosses a curved wall.')
    native=objects['launch']
    e,h,n=compute_mode(frequency=LIGHT/1.55e-6,inv_permittivities=native._inv_permittivity,
        inv_permeabilities=native._inv_permeability,resolution=dx*1e-6,direction=direction,mode_index=0,filter_pol='te',dtype=jnp.float32)
    e,h,_=canonical_source_profile(frame(np.asarray(e),axis),frame(np.asarray(h),axis,axial=True))
    e,h=frame(e,axis),frame(h,axis,axial=True)
    native=native.aset('_E',jax.device_put(e,target)).aset('_H',jax.device_put(h,target))
    objects=objects.aset('object_list',[native if item.name=='launch' else item for item in objects.object_list])
    source_sha=fingerprint(np.stack([e,h]))
    waveform = waveform_probe(native,sim) if waveform_probe is not None else None
    native_ep_sha=fingerprint(np.asarray(native._inv_permittivity))
    if not max(g['top_index'],g['substrate_index'])<float(np.real(n))<g['silicon_index']:raise ValueError('Unguided launch mode.')
    weights=[]; bases={}; mode_neff=[];edges=[]; signatures=[]
    for m in monitors:
        cut=slab(m['start'],m['size'])
        if np.any(inverse[(np.array([1,3]),*cut)]):raise ValueError('Modal plane crosses a curved wall.')
        local=frame(np.asarray(diagonal[(slice(None),*cut)]),m['axis'])
        signature=fingerprint(local);signatures.append(signature)
        if signature not in bases:
            bases[signature]=port_basis(jax.device_put(local,target),1/basis_um,LIGHT*1e6/basis_um,dx,
                                        sim.time_step_duration,max(g["top_index"],g["substrate_index"]),g["silicon_index"])
        basis,details=bases[signature]; me,mh=basis['mode_e'],basis['mode_h']
        power=.5*np.real((me[:,1]*mh[:,2].conj()-me[:,2]*mh[:,1].conj()).sum(axis=(1,2)))*dx**2
        terms=np.stack([mh[:,2],-mh[:,1],-me[:,2],me[:,1]],axis=1)
        if np.max(abs(terms.imag))>1e-4*np.max(abs(terms.real)) or np.any(power<=0):raise RuntimeError('Unsupported port basis.')
        weights.append(jax.device_put((terms.real*dx**2/(4*np.sqrt(power)[:,None,None,None])).astype(np.float32),target))
        mode_neff.append(details['neff_real']);edges.append(details['edge_electric_l2_fraction'])
    links=None
    if is_device:
        raw_links,_=reciprocal_links(inverse,1/3.48**2,1/min(g['top_index'],1.44)**2)
        links=jax.device_put(raw_links,target)
        arrays=arrays.aset('inv_permittivities',jax.device_put(inverse,target))
        del raw_links
    del inverse
    dt=sim.time_step_duration*LIGHT*1e6; stride=max(1,int(.2/dt))
    attenuation = None
    if terminal_decay is not None:
        attenuation = jax.device_put(terminal_decay(g, dt), target)
    def step(carry,mat):
        if is_device:
            time_index, updated = forward_lossless_xy(carry,sim,objects,mat)
        else:
            time_index, updated = forward(state=carry,config=sim,objects=objects,key=key,
                record_detectors=False,record_boundaries=False,simulate_boundaries=True)
        if attenuation is not None:
            f = updated.fields
            updated = updated.aset('fields',f.aset('E',f.E*attenuation).aset('H',f.H*attenuation))
        return time_index, updated
    def sample(carry,mat):
        prior=jax.lax.fori_loop(0,stride-1,lambda i,st:step(st,mat),carry)
        following=step(prior,mat); old=prior[1].fields; new=following[1].fields
        signal=[]
        for m,w in zip(monitors,weights):
            sl=(slice(None),*(slice(i-1,i+n+1) for i,n in zip(m['start'],m['size'])))
            ec,hc=interpolate_fields(new.E[sl],(old.H[sl]+new.H[sl])/2)
            if m['axis']==0: transverse=jnp.stack([ec[1,0],ec[2,0],hc[1,0],hc[2,0]])
            else: transverse=jnp.stack([ec[0,:,0],ec[2,:,0],-hc[0,:,0],-hc[2,:,0]])
            coeff=w*transverse
            a=coeff[:,:2].sum(axis=(1,2,3)); b=coeff[:,2:].sum(axis=(1,2,3))
            signal.append(jnp.stack([a+b,a-b],axis=-1))
        modal=jnp.stack(signal)
        if field_observer is not None:
            return following,(modal,field_observer.sample(new,old,interpolate_fields,jnp))
        return following,modal
    chunk=16
    size=sim.time_steps_total//stride
    if field_observer is None:
        size=(size//chunk)*chunk
    else:
        field_observer.start(dt*stride,size)
    state=(jnp.int32(0),arrays)
    jax.block_until_ready((state,weights,links))
    compiled={}
    for count in {min(chunk,size),size%chunk}-{0}:
        def evolve(st,mat):return jax.lax.scan(lambda carry,_:sample(carry,mat),st,None,length=count)
        with timer.compile():
            compiled[count]=jax.jit(evolve,donate_argnums=(0,)).lower(state,links).compile()
    traces=[]; diagnostics=[]
    check_fields = config.get('whole_field_diagnostic', False)
    @jax.jit
    def field_statistics(e, h):
        return jnp.stack([jnp.maximum(jnp.max(abs(e)),jnp.max(abs(h))),
                          jnp.mean(e**2)+jnp.mean(h**2)])
    timer.begin_steps()
    try:
        for first in range(0,size,chunk):
            count=min(chunk,size-first)
            with timer.step():
                state,signal=compiled[count](state,links);jax.block_until_ready((state,signal))
            if field_observer is not None:
                signal,planes=signal
                field_observer.accumulate(np.asarray(planes))
            signals=np.asarray(signal)
            finite=np.isfinite(signals).all()
            if check_fields:
                f = state[1].fields
                stats=np.asarray(field_statistics(f.E,f.H)).tolist()
                diagnostics.append([int(state[0]),*[float(v) if np.isfinite(v) else None for v in stats]])
                finite = finite and np.isfinite(stats).all()
            if not finite:
                if check_fields:
                    timer.end_steps()
                    perf=timer.report(shape=shape,steps=int(state[0]),dt_seconds=sim.time_step_duration,spacing_um=dx,pml_cells=pml)
                    failed=dict(config=config,sources=sources,versions=versions,device=str(target),device_name=target.device_kind,
                                reason='Nonfinite modal signal or whole-volume field norm',diagnostics=diagnostics,
                                performance=perf,wall_s=time.monotonic()-started)
                    with tempfile_file(directory/(stem+'.failed.json'),'w') as out:json.dump(failed,out,allow_nan=False)
                raise ValueError('Nonfinite numerical signal.')
            traces.append(signals)
    finally:
        timer.end_steps()
    if state[1].fields.E.device!=target:raise RuntimeError('Final field left requested GPU.')
    steps=int(state[0]); perf=timer.report(shape=shape,steps=steps,dt_seconds=sim.time_step_duration,spacing_um=dx,pml_cells=pml)
    traced=np.concatenate(traces)
    data=dict(time_um_c=dt*stride*np.arange(1,len(traced)+1),projections=traced,
              neff=np.asarray(mode_neff),basis_wavelengths_um=basis_um)
    if field_observer is not None:
        data.update(field_observer.arrays())
    if check_fields:
        data['field_statistics_step_peak_meansquare'] = np.asarray(diagnostics)
    with tempfile_file(arrays_file,'wb') as out:np.savez_compressed(out,**data)
    report=dict(config=config,sources=sources,versions=versions,device=str(target),device_name=target.device_kind,
                source_profile_hash=source_sha,source_material_hash=native_ep_sha,source_neff=float(np.real(n)),
                plane_material_hash=signatures,mode_edge_fraction=edges,material_sha256=material_hash,
                performance=perf,wall_s=time.monotonic()-started,arrays_sha256=file_sha(arrays_file))
    if waveform is not None: report['source_waveform'] = waveform
    if config.get('study')=='straight-registration':
        report['quasi_te_fraction']=[bases[h][1]['ey_transverse_fraction'] for h in signatures]
        report['precision']='float32 FDTD; complex128 host Fourier projection'
    with tempfile_file(dest,'w') as out:json.dump(report,out,indent=2,allow_nan=False)
    return report


from contextlib import contextmanager
import tempfile
@contextmanager
def tempfile_file(path,mode):
    with tempfile.NamedTemporaryFile(mode=mode,dir=path.parent) as out:
        yield out
        out.flush();os.fsync(out.fileno())
        os.link(out.name,path)


def spectrum(data,fraction=1.):
    t=data['time_um_c']; stop=int(len(t)*fraction)
    dft=np.exp(2j*np.pi*t[:stop][None,:]/WAVES[:,None])
    x=data['projections'][:stop]
    amps=(dft @ x.reshape(stop,-1)).reshape(len(WAVES),*x.shape[1:])*(t[1]-t[0])
    lo=np.clip(np.searchsorted(BASIS,WAVES,side='right')-1,0,len(BASIS)-2)
    row=np.arange(len(WAVES)); a=(WAVES-BASIS[lo])/(BASIS[lo+1]-BASIS[lo])
    return (1-a[:,None,None])*amps[row,:,lo]+a[:,None,None]*amps[row,:,lo+1]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vendor',choices=CASES,required=True);p.add_argument('--resolution',choices=(20,24),type=int,required=True)
    p.add_argument('--role',choices=ROLES,required=True);p.add_argument('--launch',choices=('bus','leg'),required=True)
    p.add_argument('--duration-scale',type=int,choices=(1,2),default=1)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=acquire(a.vendor,a.resolution,a.role,a.launch,a.output,a.duration_scale)
    print(json.dumps(dict(device=result['device'],performance=result['performance'],wall_s=result['wall_s'])))
