"""Native FDTDX 0.6.3 physical mesh, signed field planes, and memory admission for a finite straight grating."""
import argparse
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from scripts.calibrate_finite_grating import settings, WL, sampled_gaussian_fields
from scripts.finite_grating_metric_grid import mesh, permittivity_planes
from scripts.gpu_timing import StageTiming
from scripts.grating_mirror import positive_count,full_plane
from scripts.metric_observation_plane import center_observation
from scripts import metric_physical_study as studies

C=299792458.
ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'docs/verification/finite-fiber-rectilinear-device-protocol.json'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def array_sha(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def indices(arr,low,high):
    lo,hi=int(np.argmin(abs(arr-low))),int(np.argmin(abs(arr-high)))
    if not lo<hi:
        raise ValueError('Physical detector aperture was lost.')
    return lo,hi


def make(layout,nm,role,backend,stage,domain='mirror-y',study=None):
    import fdtdx
    import jax
    import jax.numpy as jnp
    from fdtdx.core.jax.pytrees import autoinit,frozen_field
    from fdtdx.objects.object import RealCoordinateConstraint
    if version('fdtdx')!='0.6.3':
        raise ValueError('Metric-aware FDTDX version 0.6.3 is required.')
    if study is not None and layout not in ('compact','tidy3d'):
        raise ValueError('Physical controls apply only to the registered straight grating family.')
    if study in studies.ETCH and nm not in (20,40):
        raise ValueError("Etch study requires the 20 nm tooth mesh or 40 nm admission ladder.")
    etch = studies.module(study) if study in studies.ETCH and layout == "tidy3d" and nm == 20 else None
    sheet = etch is studies.metric_sheet
    transverse = (study==studies.TRANSVERSE and etch is not None) or sheet
    focusing=layout in ('lumerical','ansys-compact')
    if focusing:
        from scripts import metric_focusing_setup as fiber
        from scripts.metric_focusing_grating import materials
        m=fiber.parameters(layout)
        axes,upper_i=fiber.axes(layout,nm)
        x,y,z=axes
    else:
        m=settings(layout,12)
        x,y,old_z=mesh(nm,layout)
        if study is not None and layout=='tidy3d':
            x=studies.mesh_x(x,m,nm,study)
        if etch:
            old_z = etch.vertical(old_z, study)
        if transverse:
            y=etch.lateral(y)
        z,upper_i=center_observation(old_z)
        axes=(x,y,z)
    shape=tuple(len(a)-1 for a in axes)
    mid=shape[1]//2
    mirror=domain=='mirror-y'
    if transverse and not mirror:
        raise ValueError("Transverse control requires y mirror")
    native_axes=(x,y[mid:] if mirror else y,z)
    native_shape=tuple(len(a)-1 for a in native_axes)
    target=jax.devices(backend)[0]
    if target.platform!=backend:
        raise RuntimeError('Unavailable requested execution target.')
    grid=fdtdx.RectilinearGrid(**{f'{a}_edges':jax.device_put(np.asarray(v*1e-6,dtype=np.float32),target)
                                  for a,v in zip('xyz',native_axes,strict=True)})
    bandwidth=.5*C*1e6*(1/WL[0]-1/WL[-1])
    if layout in ('compact','ansys-compact'):
        bandwidth=.18*C*1e6/1.55
    t_off=12/(2*np.pi*bandwidth)
    time_limit=m['max_time_fs']*1e-15 if layout in ('tidy3d','lumerical') else (720.e-15 if stage=='settling' else 160.e-15)
    if study in studies.TERMINALS and layout=='tidy3d':
        time_limit=3600.e-15
    if study in studies.COLLECTIONS and etch:
        time_limit=etch.CONFIG_FS*1e-15
    cfg=fdtdx.SimulationConfig(time=time_limit,grid=grid,backend=backend,
                               courant_factor=etch.courant(grid) if etch else .96,dtype=jnp.float32,
                               symmetry=(0,0,0))
    if cfg.backend!=backend:
        raise RuntimeError('Native target selection changed.')
    block=fdtdx.SimulationVolume(name='domain',partial_grid_shape=native_shape,material=fdtdx.Material(permittivity=1.))
    pml={}
    interior=[]
    for axis,edges in enumerate(axes):
        lo,hi=indices(edges,edges[0]+m['pml'],edges[-1]-m['pml'])
        interior.append((lo,hi))
        pml['thickness_grid_min'+'xyz'[axis]]=lo
        pml['thickness_grid_max'+'xyz'[axis]]=len(edges)-1-hi
    bc_args=dict(pml)
    if mirror:
        bc_args.update(boundary_type_miny='pec',thickness_grid_miny=1)
        pml['thickness_grid_miny']=0
    bounds,cons=fdtdx.boundary_objects_from_config(fdtdx.BoundaryConfig(**bc_args),block)
    objs=[block,*bounds.values()];cons=list(cons)
    def coords(key,value):
        return int(np.argmin(abs(axes[key][:-1]-value)))
    xin0,xin1=interior[0];yi0,yi1=interior[1]
    if transverse:
        yi0,yi1=yi0+etch.PAD,yi1-etch.PAD
    uy0,uy1=(yi0-etch.WIDE,yi1+etch.WIDE) if transverse else (yi0,yi1)
    if sheet:
        yi0,yi1=uy0,uy1
    def clipx(c,hw):
        return max(xin0,coords(0,c-hw)),min(xin1,coords(0,c+hw)+1)
    if focusing:
        sx0,sx1=clipx(m['beam_x'],m['source_half_span'])
        sx2,sx3=clipx(m['beam_x'],m['upper_half_span'])
        sy0,sy1=indices(y,-1.25,1.25)
        sz0,sz1=indices(z,-1.075,1.175)
        outx=coords(0,m['output_x'])
        from scripts.lumerical_grating3d import lp01
        phase_index=lp01(m['fiber_radius'],m['fiber_core_n'],m['fiber_clad_n'],1.55)[2]
    else:
        sx0,sx1=clipx(m['beam_x'],2*m['waist'])
        sx2,sx3=clipx(m['beam_x'],2.2*m['waist'])
        if study in studies.COLLECTIONS and layout=='tidy3d':
            sx2=studies.module(study).extend(x,xin0,sx2)
        sy0,sy1=indices(y,-1,1)
        sz0,sz1=indices(z,.13-.78,.13+.78)
        outx=coords(0,-m['taper']-m['buffer']/2)
    @autoinit
    class RegisteredSheet(fdtdx.UniformPlaneSource):
        horizontal_center_m:float=frozen_field()
        vertical_center_m:float=frozen_field()
        def apply(self,key,inv_permittivities,inv_permeabilities,*args,**kwargs):
            # The single LP01 modal phase index sets one delay across the core and tail.
            if focusing:
                inv_permittivities=inv_permittivities.at[:,*self.grid_slice].set(1/phase_index**2)
            return super().apply(key,inv_permittivities,inv_permeabilities,*args,**kwargs)
        def _get_center(self,key):
            # Native reduction starts at the original y=0 plane. Tilted phase origin stays at physical beam center.
            return jnp.asarray([self.horizontal_center_m,self.vertical_center_m],dtype=self._config.dtype)
    wave=fdtdx.WaveCharacter(wavelength=1.55e-6)
    freqs=tuple(fdtdx.WaveCharacter(wavelength=float(w)*1e-6) for w in WL)
    source=RegisteredSheet(name='beam',partial_grid_shape=(sx1-sx0,yi1-(mid if mirror else yi0),1),direction='-',wave_character=wave,
                  horizontal_center_m=float((m['beam_x']-x[sx0])*1e-6),vertical_center_m=0. if mirror else float(-y[yi0]*1e-6),fixed_E_polarization_vector=(0.,1.,0.),
                  azimuth_angle=m['angle_deg'],normalize_by_energy=False,
                  temporal_profile=fdtdx.GaussianPulseProfile(spectral_width=fdtdx.WaveCharacter(frequency=bandwidth),center_wave=wave),
                  switch=fdtdx.OnOffSwitch(end_time=t_off))
    def add(obj,start):
        objs.append(obj)
        cons.append(RealCoordinateConstraint(object=obj.name,axes=(0,1,2),sides=('-','-','-'),
                     coordinates=tuple(float((max(0.,y[i]) if mirror and k==1 else axes[k][i])*1e-6) for k,i in enumerate(start))))
    def detector(name,start,dims):
        if mirror:
            dims=(dims[0],positive_count(start[1],dims[1],mid),dims[2])
        add(fdtdx.PhasorDetector(name=name,partial_grid_shape=dims,wave_characters=freqs,scaling_mode='pulse',
                                exact_interpolation=True),start)
    add(source,(sx0,yi0,coords(2,m['source_z'])))
    detector('upper',(sx2,uy0,upper_i),(sx3-sx2,uy1-uy0,1))
    if role=='device':
        detector('output',(outx,sy0,sz0),(1,sy1-sy0,sz1-sz0))
    if layout in ('tidy3d','lumerical') or stage=='settling':
        x0,x1=interior[0];y0,y1=interior[1];z0,z1=interior[2]
        energy=fdtdx.EnergyDetector(name='energy',partial_grid_shape=(x1-x0,y1-(mid if mirror else y0),z1-z0),
             exact_interpolation=True,reduce_volume=True,plot=False,switch=fdtdx.OnOffSwitch(interval=max(1,round(4e-15/cfg.time_step_duration))))
        add(energy,(x0,y0,z0))
    key=jax.random.PRNGKey(0)
    native,arr,params,cfg,_=fdtdx.place_objects(object_list=objs,config=cfg,constraints=cons,key=key)
    redges=tuple(np.asarray(cfg.resolved_grid.edges(k),dtype=float)/1e-6 for k in range(3))
    for aa,actual in zip(native_axes,redges,strict=True):
        np.testing.assert_allclose(aa,actual,atol=1e-5,rtol=0)
    reduced_shape=native_shape
    if arr.fields.E.shape!=(3,*reduced_shape):
        raise ValueError('The native electric symmetry wall differs from requested physical topology.')
    if role=='device' or focusing:
        inv=np.empty((3,*reduced_shape),dtype=np.float32)
        for component in range(3):
            planes=(materials(m,native_axes,component,role=='reference') if focusing else permittivity_planes(native_axes,component,layout))
            for k,v in enumerate(planes):
                inv[component,:,:,k]=v
        if transverse:
            common_eps = array_sha(inv[:,:,:-etch.PAD])
        eps_sha=array_sha(inv)
        arr=arr.aset('inv_permittivities',jax.device_put(inv,target))
        del inv
    else:
        eps_sha=array_sha(np.asarray(arr.inv_permittivities))
        if transverse:
            common_eps=array_sha(np.asarray(arr.inv_permittivities)[:,:,:-etch.PAD])
    arr,native,_=fdtdx.apply_params(arr,native,params,key)
    if arr.fields.E.device!=target:
        raise ValueError('Allocated electromagnetic arrays left the requested target.')
    actual_native=native['beam']
    xx=.5*(x[sx0:sx1]+x[sx0+1:sx1+1]); yy=.5*(y[yi0:yi1]+y[yi0+1:yi1+1])
    if focusing:
        e,h,_=fiber.initial_fields(m,xx,yy)
    else:
        e,h=sampled_gaussian_fields(xx,yy,m['beam_x'],m['waist'],m['angle_deg'])
    offset=mid-yi0 if mirror else 0
    if actual_native._E.shape!=e[:,:,offset:,:].shape:
        raise ValueError('Source mirror and physical aperture do not agree.')
    actual_native=actual_native.aset('_E',jax.device_put(e[:,:,offset:,:],target)).aset('_H',jax.device_put(h[:,:,offset:,:],target))
    native=native.aset('object_list',[actual_native if o.name=='beam' else o for o in native.object_list])
    metadata=dict(geometry=layout,domain=domain,local_tooth_nm=nm,role=role,setup_backend=backend,fdtdx_version=version('fdtdx'),jax_version=jax.__version__,
                  half_y_shape=list(reduced_shape),represented_shape=list(shape),pml=pml,physical_domain_um=[[float(a[0]),float(a[-1])] for a in axes],
                  source_eh_sha256=array_sha(np.stack([e,h])),source_delay_sha256=array_sha(np.stack([np.asarray(actual_native._time_offset_E),np.asarray(actual_native._time_offset_H)])),
                  source_z_lower_edge_um=float(z[coords(2,m['source_z'])]),upper_z_lower_edge_um=float(z[upper_i]),upper_z_colocated_um=float((z[upper_i]+z[upper_i+1])/2),
                  output_x_lower_edge_um=float(x[outx]),dt_seconds=cfg.time_step_duration,source_ends_fs=t_off*1e15,
                  epsilon_sha256=eps_sha,protocol_sha256=sha(PROTOCOL),worker_sha256=sha(Path(__file__).resolve()),
                  grid_implementation_sha256=sha(ROOT/'scripts/finite_grating_metric_grid.py'),
                  observation_implementation_sha256=sha(ROOT/'scripts/metric_observation_plane.py'))
    if study is not None:
        metadata.update(studies.provenance(study,PROTOCOL,sha))
    if transverse:
        metadata["common_epsilon_sha256"]=common_eps
    if sheet:
        metadata.update(etch.proof(xx,yy,e,h,np.stack([np.asarray(actual_native._time_offset_E),
                                                     np.asarray(actual_native._time_offset_H)])))
    if etch:
        if cfg.time_step_duration != etch.DT:
            raise ValueError("Native timing changed on placement.")
        metadata["courant_factor"] = cfg.courant_factor
        sheet_z = coords(2, m["source_z"])
        y0 = 0 if mirror else yi0
        count = lambda i, end: positive_count(i, end-i, mid) if mirror else end-i
        expected = {
            "beam": ((sx0,sx1), (y0,y0+yi1-(mid if mirror else yi0)), (sheet_z,sheet_z+1)),
            "upper": ((sx2,sx3), (y0,y0+count(uy0,uy1)), (upper_i,upper_i+1))}
        if role == "device":
            guide_y = 0 if mirror else sy0
            expected["output"] = ((outx,outx+1), (guide_y,guide_y+count(sy0,sy1)), (sz0,sz1))
        for name, bounds in expected.items():
            if native[name].grid_slice_tuple != bounds:
                raise ValueError(f"Placed {name} slice {native[name].grid_slice_tuple} differs from {bounds}")
        metadata["verified_native_slices"] = expected
    if focusing:
        metadata.update(curved_geometry_sha256=sha(ROOT/'scripts/metric_focusing_grating.py'),
                        fiber_implementation_sha256=sha(ROOT/'scripts/metric_focusing_setup.py'),
                        fiber_phase_index=phase_index,nominal_tooth_count=m['teeth'],
                        source_center_x_um=m['beam_x'],source_center_y_um=0.)
        metadata['protocol_sha256']=sha(ROOT/'docs/verification/finite-fiber-ansys-metric-protocol.json')
    positions=dict(mirror_middle=mid,upper_y_start=uy0,port_y_start=sy0,upper_x_edges_um=x[sx2:sx3+1],upper_y_edges_um=y[uy0:uy1+1],port_y_edges_um=y[sy0:sy1+1],
                   port_z_edges_um=z[sz0:sz1+1],edges_x_um=x,edges_y_um=y,edges_z_um=z,wavelength_um=WL)
    if layout in ('tidy3d','lumerical') or stage=='settling':
        schedule=np.flatnonzero(np.asarray(native['energy']._is_on_at_time_step_arr))
        positions['energy_time_fs']=schedule*cfg.time_step_duration*1e15
    return target,cfg,key,native,arr,metadata,positions


def run(layout,nm,role,device,stage,output,admission=None,domain='mirror-y',max_new_windows=None,study=None):
    import fdtdx
    import jax
    import jax.numpy as jnp
    from fdtdx.fdtd.forward import forward

    if device=='gpu' and stage!='plan' and domain!='mirror-y':
        raise ValueError('GPU memory admission covers the measured electric-mirror domain only. Full-domain comparison is available on compact CPU controls.')
    if stage=='run' and layout not in ('tidy3d','lumerical'):
        raise ValueError('Choose smoke or settling for an eight-tooth compact control.')
    if stage in ('plan','probe') and device!='gpu':
        raise ValueError('CUDA memory admission explicitly requires the GPU.')
    if stage in ('smoke','settling') and layout not in ('compact','ansys-compact'):
        raise ValueError('Use the compact demonstrator for bounded physics smoke tests.')
    if layout in ('tidy3d','lumerical') and stage=='run' and device!='gpu':
        raise ValueError('Full finite-device acquisitions require the explicitly selected NVIDIA target.')
    if device=='gpu' and stage!='plan' and not (layout in ('compact','ansys-compact') and nm==40 and stage=='probe' and domain=='mirror-y'):
        from scripts.finite_metric_admission import accept
        accept(admission,nm,role,layout,study)
    target=jax.devices(device)[0]
    if device=='gpu' and study in studies.COLLECTIONS:
        probe=(jax.device_put(np.arange(4),target)**2).block_until_ready()
        if 'NVIDIA' not in target.device_kind or probe.device!=target or int(probe.sum())!=14:
            raise RuntimeError('Failed explicit NVIDIA placement check')
    host=jax.devices('cpu')[0]
    setup=host if stage=='plan' else target
    with jax.default_device(setup):
        _,cfg,key,native,arrays,m,coords=make(layout,nm,role,setup.platform,stage,domain,study)
        state=(jnp.array(0,dtype=jnp.int32),arrays)
    if study in studies.COLLECTIONS and stage=='run':
        studies.module(study).check_native(output.resolve().parents[2],m,coords)
    shape=m['half_y_shape']
    def evolve(st,last):
        return jax.lax.while_loop(lambda s:s[0]<last,lambda s:forward(s,cfg,native,key,record_detectors=True,
                                  record_boundaries=False,simulate_boundaries=True),st)
    m.update(requested_target=device,actual_execution_device=None,measured_stage=stage)
    checkpoint=None
    output.mkdir(exist_ok=True,parents=True)
    stem=f'{layout}-{domain}-{nm}nm-{role}-{stage}-{device}'
    report=output/(stem+'.json')
    if report.exists():
        raise FileExistsError(report)
    if stage=='plan':
        from jax.sharding import SingleDeviceSharding
        sharding=SingleDeviceSharding(target)
        def abstract(a):
            a=jnp.asarray(a)
            return jax.ShapeDtypeStruct(a.shape,a.dtype,sharding=sharding,weak_type=a.weak_type)
        spec=jax.tree.map(abstract,state)
        last=jax.ShapeDtypeStruct((),jnp.int32,sharding=sharding)
        with jax.default_device(target):
            compiled=jax.jit(evolve,donate_argnums=(0,)).lower(spec,last).compile()
        m.update(executed_steps=0,cuda_device_kind=target.device_kind)
    else:
        timer=StageTiming(target)
        with timer.compile():
            compiled=jax.jit(evolve,donate_argnums=(0,)).lower(state,jnp.array(1,dtype=jnp.int32)).compile()
        ends=([1] if stage=='probe' else [min(math.ceil(t*1e-15/cfg.time_step_duration),cfg.time_steps_total) for t in
              ((60.,100.,150.) if stage=='smoke' else tuple(range(60,721,60)) if stage=='settling' else tuple(range(360,2041,120)))])
        if study in studies.TERMINALS and layout=='tidy3d' and stage=='run':
            from scripts.metric_terminal_control import windows
            ends=[min(math.ceil(t*1e-15/cfg.time_step_duration),cfg.time_steps_total) for t in windows()]
        fixed = study in studies.ETCH and stage == "run"
        if fixed:
            if nm != 20:
                raise ValueError("The 40 nm grating supports profile measurements only.")
            last = studies.module(study).END_FS[role]
            ends = [math.ceil(t*1e-15/cfg.time_step_duration) for t in range(360, last+1, 120)]
            if ends[-1] > cfg.time_steps_total:
                raise ValueError("The registered etch horizon exceeds the configured duration.")
        ends=list(dict.fromkeys(ends))
        def observe(st):
            samples={}
            for name in ('upper','output') if role=='device' else ('upper',):
                p=np.asarray(st[1].detector_states[name]['phasor'])[0]
                if domain=='mirror-y':
                    aperture='port' if name=='output' else 'upper'
                    start=coords[aperture+'_y_start']
                    count=len(coords[aperture+'_y_edges_um'])-1
                    p=full_plane(p,3,1,start,count,coords['mirror_middle'])
                if not np.isfinite(p).all():
                    raise ValueError('Non-finite native electromagnetic fields.')
                samples[name]=p
            if layout in ('tidy3d','lumerical') or stage=='settling':
                samples['energy_history']=np.asarray(st[1].detector_states['energy']['energy'])[:,0]
            return samples
        if stage=='probe':
            timer.begin_steps()
            with timer.step():
                state=compiled(state,jnp.asarray(1,dtype=jnp.int32))
                jax.block_until_ready(state)
            timer.end_steps()
            if state[1].fields.E.device!=target or int(state[0])!=1:
                raise ValueError('Expected exactly one native CUDA step.')
            perf=timer.report(shape=shape,steps=1,dt_seconds=cfg.time_step_duration,
                 spacing_um=min(np.diff(a).min() for k,a in coords.items() if k.startswith('edges_')),pml_cells=m['pml']['thickness_grid_minz'])
        else:
            from scripts.finite_metric_evolution import advance
            m['evolution_implementation_sha256']=sha(ROOT/'scripts/finite_metric_evolution.py')
            m['restart_implementation_sha256']=sha(ROOT/'scripts/metric_native_checkpoint.py')
            duration=None
            if layout in ('tidy3d','lumerical') or stage=='settling':
                from scripts.metric_duration import Duration
                m['duration_implementation_sha256']=sha(ROOT/'scripts/metric_duration.py')
                duration=Duration(role,m,coords,output,stem)
                if fixed:
                    duration = studies.module(study).FixedHorizon(duration, ends[-1])
                if study in studies.TERMINALS and layout=='tidy3d' and role=='device':
                    from scripts.metric_terminal_control import MinimumDuration
                    duration=MinimumDuration(duration,m['dt_seconds'])
            arrays,perf,checkpoint=advance(compiled,state,target,m,coords,ends,output/(stem+'-resume'),observe,timer.compile_s,max_new_windows,duration)
            if arrays is None:
                return 'paused'
            ends=[row['end'] for row in checkpoint.summaries()]
            if duration is not None:
                m['duration']=duration.evaluate(checkpoint)
            if arrays['upper'].shape[2:]!=(6,len(coords['upper_x_edges_um'])-1,len(coords['upper_y_edges_um'])-1,1):
                raise ValueError('Unfolded upper detector coordinates differ from the registered aperture.')
            if 'output' in arrays and arrays['output'].shape[2:]!=(6,1,len(coords['port_y_edges_um'])-1,len(coords['port_z_edges_um'])-1):
                raise ValueError('Unfolded guide detector coordinates differ from the registered aperture.')
            from scripts.metric_native_checkpoint import write_arrays
            archive=output/(stem+'.npz')
            m['raw_sha256']=write_arrays(archive,{**arrays,**coords},True)
        m.update(executed_steps=ends[-1],actual_execution_device=str(target),device_kind=target.device_kind,
                 native_index_windows=ends,window_fs=[i*cfg.time_step_duration*1e15 for i in ends],performance=perf)
    stats=compiled.memory_analysis()
    m['xla_compiled_live_bytes']=stats.argument_size_in_bytes+stats.output_size_in_bytes-stats.alias_size_in_bytes+stats.temp_size_in_bytes
    with report.open('x') as f:
        json.dump(m,f,indent=2,allow_nan=False)
        f.write('\n')
    if checkpoint is not None:
        checkpoint.retire(archive)
    print(stem,shape,m['executed_steps'],m['xla_compiled_live_bytes'],flush=True)
    return 'complete'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--geometry',required=True,choices=('compact','tidy3d','ansys-compact','lumerical'));p.add_argument('--mesh-nm',required=True,type=int,choices=[40,20,10])
    p.add_argument('--role',choices=('reference','device'),required=True);p.add_argument('--device',choices=('cpu','gpu'),required=True)
    p.add_argument('--stage',choices=('plan','probe','smoke','settling','run'),required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--admission',type=Path);p.add_argument('--domain',choices=('full','mirror-y'),default='mirror-y')
    p.add_argument('--max-new-windows',type=int,help='Checkpoint this many new physical intervals, then release the target.')
    studies.cli(p)
    a=p.parse_args()
    if a.max_new_windows is not None and (a.max_new_windows<1 or a.stage not in ('run','smoke','settling')):
        p.error('Choose a positive window count for a native run or smoke acquisition.')
    if a.device=='gpu':
        import fcntl
        with open(os.environ.get('PHOTONICS_GPU_LOCK','/tmp/photonics-v012-gpu.lock'),'a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            from scripts.finite_metric_admission import ResourceMonitor
            from scripts.metric_target_resources import continue_from, record
            stem=f'{a.geometry}-{a.domain}-{a.mesh_nm}nm-{a.role}-{a.stage}-{a.device}'
            start=continue_from(a.output,stem)
            with ResourceMonitor() as monitor:
                result=run(a.geometry,a.mesh_nm,a.role,a.device,a.stage,a.output,a.admission,a.domain,a.max_new_windows,a.physical_study)
            record(a.output,stem,start,result=='paused',monitor.result())
    else:
        run(a.geometry,a.mesh_nm,a.role,a.device,a.stage,a.output,a.admission,a.domain,a.max_new_windows,a.physical_study)
