"""Time-domain isotropic ADEs and a common physical electric-field probe on a finite labelled layout."""
from importlib.metadata import version
from io import BytesIO
from itertools import product
from pathlib import Path
import time
import zipfile

import numpy as np
from ..layout_grid import rasterize
from .fdtdx_adapter import _runtime
from .fdtdx_taper import _save_fields
from scripts.gpu_timing import StageTiming

SI_OMEGA=2*np.pi*299792458.*1.e6


def probe_stencil(shape,resolution,point):
    position=np.array([point[a] for a in 'xyz'])*resolution+np.array(shape)/2
    corners=np.array(list(product((0,1),repeat=3)))
    grids=[];weights=[]
    for offsets in np.eye(3)*.5:
        coordinates=position-offsets
        lower=np.floor(coordinates).astype(int);fraction=coordinates-lower
        indices=lower[None,:]+corners
        if (indices<0).any() or (indices>=shape).any():raise ValueError('Electric probe stencil crosses the physical domain.')
        grids.append(indices);weights.append(np.prod(np.where(corners,fraction,1-fraction),axis=1))
    return np.asarray(grids,np.int32),np.asarray(weights)


def label_models(config):
    scene=config['geometry'];known={m['id']:m for m in scene['materials']}
    result=[(float(config['cladding_index'])**2,[])]
    for obj in scene['objects']:
        material=known.get(obj.get('material_id'),{})
        model=material.get('model')
        if model=='lorentz':result.append((material['epsilon_inf'],material['poles']))
        elif model in (None,'constant-nk') and material.get('k',0)==0:
            result.append((float(obj['refractive_index'])**2,[]))
        else:raise ValueError('FDTDX finite ADE supports scalar isotropic passive Lorentz or constant lossless material.')
    if not any(poles for _,poles in result):raise ValueError('Select at least one native Lorentz material.')
    return result


def coefficient_table(models,dt):
    table=np.zeros((len(models),max(len(poles) for _,poles in models),3),float)
    for label,(_,poles) in enumerate(models):
        for i,p in enumerate(poles):
            u=SI_OMEGA*p['resonance_per_um']*dt
            v=SI_OMEGA*p['gamma_per_um']*dt
            if v>=2 or u>=2:raise ValueError('Refine the physical time grid for the selected passive oscillator.')
            denom=1+v/2
            table[label,i]=[(2-u*u)/denom,(v/2-1)/denom,p['delta_epsilon']*u*u/denom]
    return table


def append_arrays(path,extra):
    # Retain the standard field-volume archive and add the smaller constitutive and time-domain records.
    with zipfile.ZipFile(path,'a',compression=zipfile.ZIP_DEFLATED) as out:
        existing=set(out.namelist())
        for name,value in extra.items():
            key=name+'.npy'
            if key in existing:raise ValueError('Duplicate finite-field artifact name.')
            buffer=BytesIO();np.save(buffer,np.asarray(value),allow_pickle=False)
            out.writestr(key,buffer.getvalue())


def run(config,output_dir):
    if (config.get('schema_version'),config.get('study_type'),config.get('solver'))!=(6,'layout-3d','fdtdx') or not config.get('field_probe_um') or config.get('interface_sampling','cell-center') not in ('cell-center','yee-half-open'):
        raise ValueError('Select an explicit FDTDX target, physical point probe and cell-center passive Lorentz layout.')
    start=time.perf_counter();models=label_models(config)
    spec,axes,epsilon,labels=rasterize(config,include_labels=True)
    jax,jnp,fdtdx,target=_runtime(config['device']);timer=StageTiming(target)
    from fdtdx.core.jax.pytrees import autoinit,field
    from fdtdx.fdtd.forward import forward
    from fdtdx.dispersion import DispersionModel,LorentzPole
    from fdtdx.materials import compute_ordered_names
    from fdtdx.objects.static_material.static import StaticMultiMaterialObject

    @autoinit
    class LabelledScene(StaticMultiMaterialObject):
        mapping:jax.Array=field()
        def get_voxel_mask_for_shape(self):return jnp.ones_like(self.mapping,dtype=bool)
        def get_material_mapping(self):return self.mapping

    shape=tuple(spec['grid']);dx=1/config['resolution']
    native={}
    for i,(background,poles) in enumerate(models):
        terms=tuple(LorentzPole(resonance_frequency=SI_OMEGA*p['resonance_per_um'],
                    damping=SI_OMEGA*p['gamma_per_um'],delta_epsilon=p['delta_epsilon']) for p in poles)
        native[str(i)]=fdtdx.Material(permittivity=float(background),dispersion=DispersionModel(poles=terms) if terms else None)
    names=compute_ordered_names(native)
    mapping=np.array([names.index(str(i)) for i in range(len(models))],np.int32)[labels]
    scene=LabelledScene(name='labelled-layout',partial_grid_shape=shape,materials=native,mapping=jax.device_put(mapping,target))
    sim=fdtdx.SimulationConfig(time=config['duration_fs']*1e-15,resolution=dx*1e-6,
            backend=config['device'],dtype=jnp.float32,courant_factor=.99)
    if sim.backend!=config['device']:raise RuntimeError('FDTDX selected a different target.')
    volume=fdtdx.SimulationVolume(name='domain',partial_grid_shape=shape,material=native['0'])
    pml=round(config['pml_um']/dx)
    bc=fdtdx.BoundaryConfig(**{f'thickness_grid_{s}{a}':pml for s in ('min','max') for a in 'xyz'},
        **{f'boundary_type_{s}{a}':'pml' for s in ('min','max') for a in 'xyz'})
    bounds,constraints=fdtdx.boundary_objects_from_config(bc,volume)
    @autoinit
    class ImpressedCurrent(fdtdx.PointDipoleSource):
        def apply(self,key,inv_permittivities,inv_permeabilities,dispersive_c1=None,dispersive_c2=None,dispersive_c3=None):
            # Ampère advances epsilon_inf E + P. A fixed impressed J therefore
            # adds the same current divided by epsilon_inf in every ADE medium.
            # The polarization coefficients still enter every native E update.
            return super().apply(key,inv_permittivities,inv_permeabilities)

    source=ImpressedCurrent(name='current',partial_grid_shape=(1,1,1),polarization=1,
        temporal_profile=fdtdx.SingleFrequencyProfile(num_startup_periods=4),
        wave_character=fdtdx.WaveCharacter(wavelength=config['wavelength_um']*1e-6))
    objects,arrays,params,sim,_=fdtdx.place_objects(object_list=[volume,scene,source,*bounds.values()],config=sim,key=jax.random.PRNGKey(0),
        constraints=[*constraints,scene.set_grid_coordinates(axes=(0,1,2),sides=('-','-','-'),coordinates=(0,0,0)),
            source.set_grid_coordinates(axes=(0,1,2),sides=('-','-','-'),coordinates=tuple(spec['source_grid_index']))])
    key=jax.random.PRNGKey(0);arrays,objects,_=fdtdx.apply_params(arrays,objects,params,key)
    dt=sim.time_step_duration;nsteps=sim.time_steps_total;expected=coefficient_table(models,dt)
    coeffs=(arrays.dispersive_c1,arrays.dispersive_c2,arrays.dispersive_c3)
    if any(c is None or c.device!=target or c.shape!=(expected.shape[1],1,*shape) for c in coeffs):
        raise ValueError('FDTDX did not initialize all scalar polarization coefficients on the selected device.')
    if arrays.fields.E.device!=target or arrays.dispersive_P_curr is None or arrays.dispersive_P_curr.device!=target:
        raise ValueError('The electric or native polarization state is on a different target.')
    actual_eps=np.asarray(1/arrays.inv_permittivities)
    epsilon_error=float(abs(actual_eps-epsilon[None,...]).max())
    table=np.zeros(expected.shape,dtype=np.float32);max_error=0.
    for j,c in enumerate(coeffs):
        current=np.asarray(c)[:,0]
        for pole in range(expected.shape[1]):
            max_error=max(max_error,float(abs(current[pole]-expected[labels,pole,j]).max()))
        for lab in np.unique(labels):
            sample=tuple(np.unravel_index(np.argmax(labels==lab),shape))
            table[lab,:,j]=current[(slice(None),*sample)]
    if epsilon_error>1e-5 or max_error>3e-6:raise ValueError('Native epsilon_inf or Lorentz pole placement disagrees with the physical labels.')
    ijk=tuple(spec['source_grid_index'])
    source_label=int(labels[ijk]);epsilon_infinity=float(actual_eps[(0,*ijk)])
    placed=objects.sources[0]
    period=config['wavelength_um']*1e-6/299792458.
    sample_candidates=np.arange(max(2,min(nsteps,round(5*period/dt)+2)))
    samples=-np.cos(2*np.pi*sample_candidates*dt/period)*np.clip(sample_candidates*dt/(4*period),0,1)
    sample_step=int(np.argmax(abs(samples)))
    kick=placed.update_E(arrays.fields.E,arrays.inv_permittivities,arrays.inv_permeabilities,jnp.asarray(sample_step),False)
    measured_kick=float((kick-arrays.fields.E)[(1,*ijk)])
    expected_kick=-sim.courant_number*samples[sample_step]/epsilon_infinity
    if not np.isclose(measured_kick,expected_kick,rtol=2e-6,atol=1e-12):
        raise ValueError('The placed FDTDX source does not apply the declared fixed impressed electric current.')
    current_check={'convention':'Fixed impressed electric current; additive Ey step uses inverse epsilon_inf.',
        'source_label':source_label,'epsilon_inf':epsilon_infinity,'test_step':sample_step,'profile_sample':float(samples[sample_step]),
        'actual_zero_field_delta_Ey':measured_kick,'expected_zero_field_delta_Ey':float(expected_kick)}
    indices,weights=probe_stencil(shape,config['resolution'],config['field_probe_um'])
    ids=jax.device_put(indices,target);w=jax.device_put(weights.astype(np.float32),target)
    def sample(E):
        return jnp.sum(w*E[jnp.arange(3)[:,None],ids[:,:,0],ids[:,:,1],ids[:,:,2]],axis=1)
    def evolve(init):
        def tick(state,_):
            after=forward(state,config=sim,objects=objects,key=key,record_detectors=False,record_boundaries=False,simulate_boundaries=True)
            return after,sample(after[1].fields.E)
        return jax.lax.scan(tick,(jnp.asarray(0,jnp.int32),init),None,length=nsteps)
    init_s=time.perf_counter()-start
    with timer.compile():compiled=jax.jit(evolve).lower(arrays).compile()
    timer.begin_steps()
    try:
        with timer.step():
            (steps,final),trace=compiled(arrays);jax.block_until_ready((steps,final,trace))
    finally:timer.end_steps()
    if int(steps)!=nsteps or final.fields.E.device!=target or trace.device!=target or final.dispersive_P_curr.device!=target:
        raise ValueError('Native final field, polarization state or time trajectory changed target or duration.')
    probe=np.vstack([np.zeros((1,3),np.float32),np.asarray(trace)]);times=np.arange(nsteps+1)*dt*1e15
    if not np.isfinite(probe).all() or not np.any(probe[:,1]):raise ValueError('No finite nonzero Ey response at the selected probe.')
    output=Path(output_dir);field_shape,peaks=_save_fields(output,{'centres':axes,'dx':dx},final)
    pmax=float(np.max(abs(np.asarray(final.dispersive_P_curr))))
    if not np.isfinite(pmax):raise ValueError('Nonfinite evolved native polarization.')
    append_arrays(output/'arrays.npz',{'probe_electric':probe,'probe_times_fs':times,'design_object_labels':labels.transpose(2,1,0),
        'design_epsilon':epsilon.transpose(2,1,0),'ade_c1_c2_c3_by_label':table,
        **{f'design_{a}_um':v for a,v in zip('xyz',axes)}})
    material_rows=[]
    rotation=np.exp(-1j*SI_OMEGA*dt/config['wavelength_um'])
    for label,obj in enumerate(config['geometry']['objects'],1):
        background,poles=models[label]
        if not poles:continue
        row={'label':label,'object_id':obj['id'],'material_id':obj['material_id'],'assigned_cells':int(np.count_nonzero(labels==label))}
        if row['assigned_cells']:
            indices=np.unravel_index(np.argmax(labels==label),shape)
            coeff=table[label,:len(poles)].astype(float)
            value=background+np.sum(coeff[:,2]/(rotation-coeff[:,0]-coeff[:,1]/rotation))
            f=1/config['wavelength_um']
            physical=background+sum(p['delta_epsilon']*p['resonance_per_um']**2/(p['resonance_per_um']**2-f*f-1j*p['gamma_per_um']*f) for p in poles)
            row.update(position_um=[float(a[i]) for a,i in zip(axes,indices)],native_epsilon=[float(value.real),float(value.imag)],
                       analytic_epsilon=[float(physical.real),float(physical.imag)],complex_error=float(abs(value-physical)))
        material_rows.append(row)
    return {'material_probes':material_rows,'solver':'fdtdx','device':config['device'],'actual_device':str(target),'device_name':target.device_kind,'dimensions':'3D',
        'versions':{'fdtdx':version('fdtdx'),'jax':jax.__version__,'jaxlib':version('jaxlib'),'numpy':np.__version__},
        'field_component':'Ey','field_components':['Ex','Ey','Ez'],'field_shape':field_shape,'field_peaks':peaks,
        'field_units':'arbitrary point-current source units','array_order':'component,z,y,x','grid_shape':list(shape),'precision':'float32',
        'actual_duration_fs':float(times[-1]),'simulated_time_fs':float(times[-1]),'time_steps':nsteps,'geometry_translation':spec,
        'source':{'current_check':current_check,'type':'Ey fixed impressed electric point current, native ramped sinusoid','requested_um':spec['requested_source_um'],
                  'position_um':spec['source_um'],'wavelength_um':config['wavelength_um'],'startup_periods':4},
        'field_probe':{'position_um':config['field_probe_um'],'components':['Ex','Ey','Ez'],'samples':len(times),
                      'method':'Trilinear interpolation of each native staggered electric component at the exact physical point after each full step, including initial zeros.'},
        'dispersive_update':{'time_step_seconds':dt,'pole_count':expected.shape[1],'coefficient_axes':['scene label','pole','c1,c2,c3'],
            'maximum_absolute_coefficient_error':max_error,'maximum_final_normalized_polarization':pmax,
            'frequency_units':'Project cycles per micrometre converted to rad/s by 2πc×10⁶. Native SI timestep.',
            'labels_present':np.unique(labels).tolist(),'missing_label_coefficients':'zero-filled; inspect labels_present before using a coefficient row'},
        'boundaries':{'faces':'six PML','pml_cells':pml,'pml_um':pml*dx},
        'field_sampling':'Final electric and material arrays retain raw Yee coefficients and the regular shared cell-centre display.',
        'material_sampling':'Each physical occupied voxel uses its native scalar high-frequency dielectric and time-domain auxiliary polarization.',
        'material_grid_check':{'cells':int(epsilon.size),'maximum_absolute_error':epsilon_error},
        'performance':timer.report(shape=shape,steps=nsteps,dt_seconds=dt,spacing_um=dx,pml_cells=pml),
        'timings':{'initialization_s':init_s,'total_s':time.perf_counter()-start}}
