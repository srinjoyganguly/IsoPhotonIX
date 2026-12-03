"""Local coherent scalar Helmholtz propagation by a two-dimensional angular spectrum."""
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
import platform
import time
import numpy as np
from .scalar_wave_model import physical,LIMITS


def launch(cfg,spec):
    nx,ny=spec['grid_xy'];dx,dy=spec['pitch_xy_um']
    x=(np.arange(nx)-nx//2)*dx;y=(np.arange(ny)-ny//2)*dy
    xx,yy=np.meshgrid(x,y)
    radius2=xx*xx+yy*yy
    illumination=np.exp(-radius2/cfg['waist_um']**2) if cfg['source_type']=='gaussian' else np.ones_like(xx)
    width,height=cfg['aperture_width_um'],cfg['aperture_height_um']
    if cfg['aperture']=='slit':
        def fraction(axis,pitch,span):
            return np.clip((np.minimum(axis+pitch/2,span/2)-np.maximum(axis-pitch/2,-span/2))/pitch,0,1)
        aperture=fraction(y,dy,height)[:,None]*fraction(x,dx,width)[None,:]
    elif cfg['aperture']=='circle':
        # Average the ideal amplitude transmission over each sample. Interior/exterior pixels are exact.
        aperture=np.zeros_like(xx)
        offsets=(np.arange(8)+.5)/8-.5
        for sy in offsets:
            for sx in offsets:aperture+=((xx+sx*dx)**2+(yy+sy*dy)**2<=(width/2)**2)/64
    else:aperture=np.ones_like(xx)
    k=2*np.pi*cfg['medium_index']/cfg['wavelength_um']
    phase=-k*radius2/(2*cfg['focal_length_um']) if cfg['focal_length_um'] is not None else np.zeros_like(xx)
    if cfg.get('aberration') and cfg['aberration']['rms_waves']:
        from .pupil_aberration import opd_waves
        phase=phase+2*np.pi*opd_waves(cfg,x,y,aperture)
    return x,y,(illumination*aperture*np.exp(1j*phase)),aperture


def _edge(shape):
    ny,nx=shape
    by,bx=max(1,int(np.ceil(.05*ny))),max(1,int(np.ceil(.05*nx)))
    mask=np.ones(shape,dtype=bool);mask[by:ny-by,bx:nx-bx]=False
    return mask


def _solve(cfg,spec,xp,device=None):
    x,y,source,pupil=launch(cfg,spec);nx,ny=spec['grid_xy'];px,py=spec['padded_grid_xy'];dx,dy=spec['pitch_xy_um']
    l,r=(py-ny)//2,(px-nx)//2;roi=np.s_[l:l+ny,r:r+nx]
    padded=np.zeros((py,px),complex);padded[roi]=source
    initial_power=float(np.sum(abs(source)**2)*dx*dy)
    if not initial_power>0:raise ValueError('Source aperture has zero sampled intensity.')
    physical_edge=float(np.sum(abs(source[_edge(source.shape)])**2)*dx*dy/initial_power)
    halfspace=cfg['medium_index']/cfg['wavelength_um']
    fx=np.fft.fftfreq(px,dx)[None,:];fy=np.fft.fftfreq(py,dy)[:,None]
    radicand=halfspace**2-fx**2-fy**2
    kz=np.sqrt(radicand.astype(complex));prop=radicand>0
    native_z=xp.asarray(2j*np.pi*kz)
    event=None
    if device is not None:
        from scripts.gpu_timing import StageTiming
        event=StageTiming(device);event.begin_steps()
    def done(array):
        if device is not None:
            array.block_until_ready()
            if array.devices()!={device}:raise ValueError('Requested NVIDIA placement differs from a native FFT result.')
        return array
    begin=time.perf_counter()
    with event.step() if event else nullcontext():
        spectrum=done(xp.fft.fft2(xp.asarray(padded)))
    forward_fft_seconds=time.perf_counter()-begin
    spectral_power=abs(np.asarray(spectrum))**2
    total=spectral_power.sum()
    high=(abs(fx)>=.85*.5/dx)|(abs(fy)>=.85*.5/dy)
    nyquist=float(spectral_power[high].sum()/total)
    evanescent=float(spectral_power[radicand<0].sum()/total)
    norm=dx*dy/(px*py)
    axial_input=float(np.sum(spectral_power*kz.real/halfspace)*norm)
    if not axial_input>0:raise ValueError('No resolved forward scalar flux.')
    safe=np.where(prop,kz.real,np.inf)
    outer=_edge(padded.shape);fields=[];diagnostics=[];plane_times=[];masks=[]
    for z in cfg['distances_um']:
        tick=time.perf_counter()
        if z==0:
            field_full=padded
            axial=axial_input
        else:
            with event.step() if event else nullcontext():
                modulated=spectrum*xp.exp(native_z*z)
                evolved=done(xp.fft.ifft2(modulated))
            field_full=np.asarray(evolved)
            axial=float(np.sum(abs(np.asarray(modulated))**2*kz.real/halfspace)*norm)
        plane_times.append(time.perf_counter()-tick)
        cropped=field_full[roi].copy()
        intensity=abs(field_full)**2;captured=abs(cropped)**2
        represented=float(intensity.sum()*dx*dy);crop_power=float(captured.sum()*dx*dy)
        crop_fraction=crop_power/represented;edge=float(intensity[outer].sum()*dx*dy/represented)
        # Adjacent angular-spectrum transfer samples must resolve the phase slope.
        alias=prop&((z*abs(fx)/safe>px*dx/2)|(z*abs(fy)/safe>py*dy/2))
        if z>0:alias |= radicand==0  # The transfer phase slope diverges at the grazing order.
        alias_fraction=float(spectral_power[alias].sum()/total)
        ok=bool(alias_fraction<=LIMITS['maximum_unresolved_spectral_fraction'] and nyquist<=LIMITS['maximum_near_nyquist_spectral_fraction']
                and edge<=LIMITS['maximum_padded_edge_intensity_fraction'] and physical_edge<=LIMITS['maximum_source_edge_intensity_fraction'])
        ix=captured.sum(axis=0);iy=captured.sum(axis=1)
        mx=float(ix@x/ix.sum());my=float(iy@y/iy.sum())
        widths=[2*float(np.sqrt(ix@(x-mx)**2/ix.sum())),2*float(np.sqrt(iy@(y-my)**2/iy.sum()))]
        visible=captured>captured.max()*LIMITS['phase_relative_intensity_floor']
        fields.append(cropped);masks.append(visible & ok)
        diagnostics.append(dict(distance_um=z,scene_z_um=spec['source_plane_z_um']+z,qualified=ok,
            near_nyquist_fraction=nyquist,undersampled_transfer_fraction=alias_fraction,padded_edge_fraction=edge,
            launch_edge_fraction=physical_edge,evanescent_spectral_fraction=evanescent,
            full_integrated_intensity=represented,cropped_integrated_intensity=crop_power,captured_fraction=crop_fraction,
            normalized_cropped_intensity=crop_power/initial_power,axial_scalar_flux=axial,
            relative_axial_flux_drift=(axial-axial_input)/axial_input,centroid_xy_um=[mx,my],second_moment_radius_xy_um=widths,
            moments_qualified=bool(ok and crop_fraction>=LIMITS['minimum_cropped_fraction_for_beam_moments'])))
    if event is not None:event.end_steps()
    arrays={'field_complex':np.stack(fields),'phase_valid':np.stack(masks),'x_um':x,'y_um':y,'distance_um':np.asarray(cfg['distances_um'],float),
            'pupil_amplitude':pupil,'plane_qualified':np.array([d['qualified'] for d in diagnostics],bool)}
    timing={'forward_fft_seconds':forward_fft_seconds,'per_plane_wall_seconds':plane_times,
            'synchronized_fft_batches':len(cfg['distances_um']),'cuda_event_seconds':event.event_s if event else None,
            'cuda_clock_note':event.note if event else 'NumPy CPU execution',
            'synchronized_fft_wall_seconds':event.step_s if event else forward_fft_seconds+sum(plane_times[1:]),
            'scope':'One forward FFT then one transfer and inverse FFT per positive distance. CUDA events include dispatch and synchronization gaps. Per-plane wall time also includes host array and flux readback.'}
    return arrays,diagnostics,timing


def _paired(cfg,spec,xp,device=None):
    arrays,rows,timing=_solve(cfg,spec,xp,device)
    if not cfg.get('aberration'):return arrays,rows,timing,{}
    from .pupil_aberration import ideal_config,opd_waves,measurements
    ideal=ideal_config(cfg)
    reference,ref_rows,ref_timing=_solve(ideal,physical(ideal),xp,device)
    x,y,pupil=arrays['x_um'],arrays['y_um'],arrays['pupil_amplitude']
    opd=opd_waves(cfg,x,y,pupil)
    idx=cfg['distances_um'].index(cfg['focal_length_um'])
    field=reference['field_complex'][-1]
    metric=measurements(cfg,x,y,pupil,opd,arrays['field_complex'][idx],field,rows[idx],ref_rows[-1])
    metric['ideal_focal_quality']=ref_rows[-1]
    arrays.update(aberration_opd_waves=opd,ideal_focal_field=field)
    first=timing['cuda_event_seconds'];second=ref_timing['cuda_event_seconds']
    timing.update(primary_cuda_event_seconds=first,reference_cuda_event_seconds=second,
        cuda_event_seconds=(first+second if first is not None and second is not None else None),
        reference_fft_wall_seconds=ref_timing['synchronized_fft_wall_seconds'],
        synchronized_fft_wall_seconds=timing['synchronized_fft_wall_seconds']+ref_timing['synchronized_fft_wall_seconds'],
        synchronized_fft_batches=spec['fft_count'])
    timing['scope']+=' Includes an additional forward and inverse transform of the matched clear reference pupil.'
    return arrays,rows,timing,{'aberration':metric}


def acquire(cfg,output):
    spec=physical(cfg);start=time.perf_counter();versions={'numpy':np.__version__,'python':platform.python_version()}
    if cfg['device']=='cpu':
        arrays,rows,timing,extra=_paired(cfg,spec,np);actual='CPU / NumPy'
    else:
        import jax
        import jax.numpy as jnp
        dev=jax.devices('cuda')[0]
        if dev.platform!='gpu' or 'NVIDIA' not in dev.device_kind.upper():raise ValueError('The angular-spectrum GPU path requires a verified NVIDIA CUDA device.')
        with jax.enable_x64(),jax.default_device(dev):
            arrays,rows,timing,extra=_paired(cfg,spec,jnp,dev)
        actual=dev.device_kind;versions.update(jax=jax.__version__,jaxlib=version('jaxlib'))
    if arrays['field_complex'].dtype!=np.complex128 or not np.isfinite(arrays['field_complex']).all():
        raise ValueError('The propagated scalar field must be finite complex128.')
    np.savez_compressed(Path(output)/'arrays.npz',**arrays)
    return dict(solver='angular-spectrum',device=cfg['device'],actual_device=actual,versions=versions,
                geometry_summary=spec,planes=rows,timings=timing,**extra,total_seconds=time.perf_counter()-start,
                precision='complex128',field_component='U',field_units='relative coherent scalar amplitude',
                convention='exp(−iωt), propagation along +z, exact scalar kz including decaying evanescent orders.',
                scope='Homogeneous scalar Helmholtz propagation with a paraxial thin phase lens when selected. Normalized optical field units.')
