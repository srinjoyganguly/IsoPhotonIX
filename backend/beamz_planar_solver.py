"""Native planar BeamZ FDTD with matched physical receivers and a measured empty-guide reference."""
import math
import time
from importlib.metadata import version
from pathlib import Path
import numpy as np
from .beamz_planar_geometry import physical,index_of
from .slab_mode_theory import dispersion


def contours(obj):
    if obj['kind']=='box':
        a,b=obj['size']['x']/2,obj['size']['y']/2
        paths=[[(-a,-b),(a,-b),(a,b),(-a,b)]]
    else:
        paths=[[(p['x'],p['y']) for p in c] for c in [obj['vertices'],*obj.get('holes',[])]]
    theta=math.radians(obj['rotation_deg']);c,s=math.cos(theta),math.sin(theta)
    return [[(obj['position']['x']+c*x-s*y,obj['position']['y']+s*x+c*y) for x,y in path] for path in paths]


def native_design(bz,cfg,spec,reference):
    L,H=spec['domain_xy_um'];g=cfg['geometry']
    offset=lambda points:[((x+L/2)*1e-6,(y+H/2)*1e-6) for x,y in points]
    materials={m['id']:m for m in g['materials']};objects=g['objects'];parts=[]
    if reference:
        w,y=spec['width_um'],spec['axis_y_um']
        paths=offset([(-L/2,y-w/2),(L/2,y-w/2),(L/2,y+w/2),(-L/2,y+w/2)])
        parts.append(bz.Polygon(vertices=paths,material=bz.Material(permittivity=spec['core_index']**2)))
    else:
        for o in objects:
            medium=bz.Material(permittivity=index_of(o,materials)**2)
            if o['kind'] in ('box','polygon'):
                ext,*interior=map(offset,contours(o))
                parts.append(bz.Polygon(vertices=ext,interiors=interior,material=medium))
            else:
                pos=offset([(o['position']['x'],o['position']['y'])])[0]
                # Bound arc chord sagitta to dx/64. Native Circle and Ring accept a polygon point count.
                count=max(48,math.ceil(math.pi/math.acos(max(-1,1-spec['dx_um']/(64*o['radius'])))))
                if o['kind']=='cylinder':part=bz.Circle(position=pos,radius=o['radius']*1e-6,points=count,material=medium)
                else:part=bz.Ring(position=pos,inner_radius=o['inner_radius']*1e-6,outer_radius=o['radius']*1e-6,points=count,material=medium)
                parts.append(part)
    return bz.Design(width=L*1e-6,height=H*1e-6,material=bz.Material(permittivity=spec['cladding_index']**2),structures=tuple(parts))


def solve_stage(cfg,spec,reference,platform):
    import beamz as bz
    from scripts.gpu_timing import StageTiming
    tic=time.perf_counter();L,H=spec['domain_xy_um'];w=np.asarray(cfg['wavelength_um']);freq=bz.LIGHT_SPEED/(w*1e-6)
    y=(H/2+spec['axis_y_um'])*1e-6;size=(0,cfg['aperture_um']*1e-6,1e-6)
    center=lambda x:((x+L/2)*1e-6,y,0.)
    f0=(freq.max()+freq.min())/2
    target=dispersion(bz.LIGHT_SPEED/f0*1e6,0,spec['core_index'],cfg['cladding_index'],spec['width_um'],'TE')[0]
    mode=bz.ModeSpec(num_modes=1,mode_index=0,polarization='tm',target_neff=target)
    src=bz.ModeSource(center=center(cfg['source_x_um']),size=size,source_time=bz.GaussianPulse(freq0=f0,fwidth=.16*f0,offset=4.),direction='+',mode_spec=mode)
    monitors=[bz.ModeMonitor(center=center(x),size=size,freqs=freq,name=k,mode_spec=mode) for k,x in zip(('left','right'),spec['planes_x_um'])]
    dx=spec['dx_um']*1e-6;dt=.8*dx/(bz.LIGHT_SPEED*math.sqrt(2));total=math.ceil(cfg['duration_fs']*1e-15/dt)
    first=round(total*9/11);interval=max(1,total//10)
    if not reference:monitors.append(bz.FieldRecorder(components=('Ez',),interval=interval,name='snapshots'))
    sim=bz.Simulation(design=native_design(bz,cfg,spec,reference),sources=[src],monitors=monitors,
                      boundaries=[bz.PML(thickness=cfg['pml_um']*1e-6,formulation='cpml')],resolution=dx,
                      time=np.arange(total)*dt,polarization='tm',normalize_source=None)
    fields=[];amp=[];cond=[];residual=[];flux=[];stage_time=[];before=None
    clock=StageTiming(platform);clock.begin_steps()
    for steps in (first,total-first):
        with clock.step():
            run=sim.advance(state=before,num_steps=steps,backend='jax',performance=False,store_full_materials=True)
            before=run.state
            for k in ('ez','hx','hy'):getattr(before,k).block_until_ready()
        if any(getattr(before,k).device!=platform for k in ('ez','hx','hy')):raise ValueError('Actual BeamZ field placement differs from the explicit target.')
        results=run.results;stage_time.append(float(np.asarray(before.current_step))*dt*1e15)
        ports=[results.mode(k) for k in ('left','right')]
        amp.append(np.stack([np.asarray(q.amps.transpose('f','direction','mode_index').sel(direction=['+','-']))[:,:,0] for q in ports]))
        cond.append([np.asarray(q.condition_number) for q in ports]);residual.append([np.asarray(q.projection_residual) for q in ports])
        flux.append([np.asarray(q.flux) for q in ports])
        fields.append([[np.asarray(results[k].dft_fields[c]) for c in ('Ez','Hx','Hy')] for k in ('left','right')])
    clock.end_steps()
    perf=clock.report(shape=spec['grid_xy'],steps=total,dt_seconds=dt,spacing_um=spec['dx_um'],pml_cells=round(cfg['pml_um']/spec['dx_um']))
    perf['compile_seconds']=None
    perf['scope']='Two native advance calls including JIT, source setup, stepping and monitor accumulation. Explicitly synchronized E/H. Final host-side modal decomposition and array serialization are outside the CUDA intervals.'
    grid=results.metadata.grid;mat=results.metadata.fields.materials
    out=dict(amplitudes=np.array(amp),condition=np.array(cond),residual=np.array(residual),flux=np.array(flux),
             port_fields=np.array(fields),window_fs=np.array(stage_time),epsilon=np.asarray(mat.permittivity).copy(),
             x_um=np.asarray(grid.x_edges)*1e6-L/2,y_um=np.asarray(grid.y_edges)*1e6-H/2)
    if not reference:
        recorder=results['snapshots']
        out.update(frames=np.array(recorder.fields['Ez']),frame_times_fs=np.array(recorder.field_times)*1e15,
                   final_ez=np.asarray(before.ez).copy(),final_hx=np.asarray(before.hx).copy(),final_hy=np.asarray(before.hy).copy())
    return out,dict(seconds=time.perf_counter()-tic,device_kind=platform.device_kind,actual_platform=platform.platform,steps=total,
                    dt_fs=dt*1e15,initial_window_steps=first,performance=perf)


def reduce_measurements(a,cfg,spec):
    ref,dev=a['reference_amplitudes'],a['device_amplitudes'];inc=ref[:,0,:,0]
    den=np.where(abs(inc)>0,inc,np.nan+0j)
    t=dev[:,1,:,0]/den;r=(dev[:,0,:,1]-ref[:,0,:,1])/den
    th=ref[:,1,:,0]/den
    worst=np.max(abs(np.stack((t[1]-t[0],r[1]-r[0],th[1]-th[0]))),axis=0)
    maxima=np.max(np.stack((a['reference_condition'],a['device_condition'])),axis=(0,1,2))
    residual=np.max(np.stack((a['reference_residual'],a['device_residual'])),axis=(0,1,2))
    refpower=abs(inc[-1])**2;fraction=refpower/max(refpower.max(),1e-40)
    ok=(fraction>=1e-4)&(maxima<=1e4)&(residual<=.20)&(worst<=.002)&np.isfinite(t[-1])&np.isfinite(r[-1])
    center=a['reference_port_fields'][-1,:,0,:,a['reference_port_fields'].shape[-1]//2]
    point=center[1]/np.where(abs(center[0])>0,center[0],np.nan+0j)
    w=np.array(cfg['wavelength_um'])
    analytic=np.array([dispersion(v,0,spec['core_index'],spec['cladding_index'],spec['width_um'],'TE')[0] for v in w])
    phase=np.angle(th[-1]*np.exp(-2j*np.pi*analytic*(spec['planes_x_um'][1]-spec['planes_x_um'][0])/w))
    return dict(transmission=t[-1],reflection=r[-1],reference_through=th[-1],center_reference_through=point,
                reference_phase_error_rad=phase,center_modal_difference_rad=np.angle(th[-1]/point),
                late_change=worst,maximum_condition=maxima,maximum_residual=residual,incident_fraction=fraction,valid_bin=ok,
                reflection_phase_valid=ok&(abs(r[-1])**2>.001),transmission_phase_valid=ok&(abs(t[-1])**2>.001),analytic_neff=analytic)


def acquire(cfg,output):
    import beamz
    import jax
    choice=cfg['device']
    if choice not in ('cpu','gpu'):raise ValueError('Select a supported BeamZ device.')
    target=jax.devices('cuda' if choice=='gpu' else 'cpu')[0]
    if target.platform!=choice or (choice=='gpu' and 'NVIDIA' not in target.device_kind.upper()):
        raise ValueError('Requested native BeamZ execution target is unavailable.')
    spec=physical(cfg);values={};timings={}
    with jax.default_device(target):
        for key in ('reference','device'):
            a,info=solve_stage(cfg,spec,key=='reference',target);timings[key]=info
            for k,v in a.items():values[key+'_'+k]=v
            if not all(np.isfinite(v).all() for v in a.values()):raise ValueError('Native BeamZ fields or monitors contain non-finite values.')
    values.update(reduce_measurements(values,cfg,spec));values['wavelength_um']=np.asarray(cfg['wavelength_um'])
    np.savez_compressed(Path(output)/'arrays.npz',**values)
    return dict(solver='beamz',device=choice,actual_device=choice.upper()+' / BeamZ JAX',device_name=target.device_kind,
                versions={k:version(k) for k in ('beamz','jax','jaxlib','numpy','scipy')},field_component='Ez',field_units='native BeamZ SI field units',
                precision=str(values['device_final_ez'].dtype),geometry_summary=spec,timings=timings,
                source={'type':'Native positive-x BeamZ fundamental Ez mode, Gaussian pulse','offset':4,'fractional_frequency_width':.16},
                boundaries={'x':'CPML on both sides','y':'CPML on both sides','z':'Invariant'},
                signed_basis='exp(+i beta x - i omega t). Native 2D ModeMonitor uses the same transverse Ez orientation and opposite Hy for the backward wave. Its amplitude reference is the Hy plane half a cell to +x of the electric sampling plane.',
                amplitude_planes_x_um=[x+.5*spec['dx_um'] for x in spec['planes_x_um']],launch='left fundamental only',
                thresholds={'incident_fraction':1e-4,'max_condition':1e4,'max_projection_residual':.20,'max_late_change':.002,'min_phase_power':.001})
