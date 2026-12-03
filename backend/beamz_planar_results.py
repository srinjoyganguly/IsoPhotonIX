"""Validate actual native planar fields, two integration windows and the measured transfer."""
import json
from pathlib import Path
import numpy as np
from .archive_io import open_artifact
from .beamz_planar_geometry import physical, index_of
from .beamz_planar_solver import reduce_measurements


def read_arrays(directory,cfg,metadata):
    with open_artifact(Path(directory)/'arrays.npz') as f,np.load(f,allow_pickle=False) as raw:a={k:raw[k] for k in raw.files}
    spec=physical(cfg);nx,ny=spec['grid_xy'];N=len(cfg['wavelength_um']);npnt=round(cfg['aperture_um']*cfg['resolution'])+1
    if metadata['geometry_summary']!=spec or not np.array_equal(a['wavelength_um'],cfg['wavelength_um']):raise ValueError('Stored native wavelengths or geometry differ from the project.')
    if metadata['amplitude_planes_x_um']!=[v+spec['dx_um']/2 for v in spec['planes_x_um']]:raise ValueError('Incorrect staggered complex reference planes.')
    if metadata.get('device') != cfg['device'] or metadata.get('solver') != 'beamz' or metadata.get('field_component') != 'Ez':
        raise ValueError('Planar field coordinates, polarization and selected hardware must match the saved study.')
    expected_thresholds={'incident_fraction':1e-4,'max_condition':1e4,'max_projection_residual':.20,'max_late_change':.002,'min_phase_power':.001}
    if metadata.get('thresholds') != expected_thresholds:
        raise ValueError('Native eligibility thresholds differ from the saved qualification policy.')
    for key in ('valid_bin','reflection_phase_valid','transmission_phase_valid'):
        if a[key].dtype != np.bool_:
            raise ValueError('Planar eligibility masks must retain their Boolean dtype.')
    if metadata.get('precision') != str(a['device_final_ez'].dtype):
        raise ValueError('Recorded field precision differs from the native Ez array.')
    materials={record['id']:record for record in cfg['geometry']['materials']}
    indices={cfg['cladding_index'],*(index_of(o,materials) for o in cfg['geometry']['objects'])}
    allowed_epsilon=np.square(sorted(indices))
    for k in ('reference','device'):
        t=metadata['timings'][k]
        if t['actual_platform']!=cfg['device'] or not t['seconds']>0:raise ValueError('Planar solver target or timing record is inconsistent.')
        if t['steps'] != spec['steps'] or t['initial_window_steps'] != round(t['steps']*9/11) or not np.isclose(t['dt_fs'],spec['nominal_dt_fs'],rtol=1e-8,atol=0):
            raise ValueError('Native timing disagrees with the configuration and requested Courant step.')
        perf=t.get('performance')
        if perf is not None and (perf['platform']!=cfg['device'] or perf['device_kind']!=t['device_kind'] or perf['steps']!=t['steps']
              or perf['cells']!=spec['cells'] or perf['grid_shape']!=spec['grid_xy'] or perf['step_batches']!=2
              or not (0 < perf['synchronized_step_seconds'] <= t['seconds'] + .01)):
            raise ValueError('Planar performance receipt differs from the synchronized native stage.')
        if cfg['device']=='gpu' and 'NVIDIA' not in t['device_kind'].upper():
            raise ValueError('A requested CUDA study does not have NVIDIA field evidence.')
        for name,shape in [('amplitudes',(2,2,N,2)),('condition',(2,2,N)),('residual',(2,2,N)),('flux',(2,2,N)),
                           ('port_fields',(2,2,3,N,npnt)),('epsilon',(ny,nx)),('window_fs',(2,))]:
            arr=a[k+'_'+name]
            if arr.shape!=shape or not np.isfinite(arr).all():raise ValueError('Invalid native '+name+' data.')
            if name in ('port_fields','amplitudes') and not np.iscomplexobj(arr):raise ValueError('Native planar Fourier phases are missing.')
        eps=a[k+'_epsilon'];src=round((cfg['source_x_um']+spec['domain_xy_um'][0]/2)/spec['dx_um'])
        if not np.allclose(a['reference_epsilon'][:,src],eps[:,src]) or not np.all(eps>=1-1e-5):
            raise ValueError('Input dielectric reference plane differs from the device or contains an invalid index.')
        # BeamZ can average cells cut by a physical boundary. Pure materials bound every cell.
        if eps.min() < min(allowed_epsilon)-1e-5 or eps.max() > max(allowed_epsilon)+1e-5:
            raise ValueError('Native permittivity lies outside the project material range.')
        port_y=spec['axis_y_um']
        cell_y=(np.arange(ny)+.5-ny/2)*spec['dx_um']
        safely_inside=np.abs(cell_y-port_y) < spec['width_um']/2-spec['dx_um']
        safely_outside=np.abs(cell_y-port_y) > spec['width_um']/2+spec['dx_um']
        for x in [cfg['source_x_um'], *spec['planes_x_um']]:
            col=round((x+spec['domain_xy_um'][0]/2)/spec['dx_um'])
            if not np.allclose(eps[safely_inside,col],spec['core_index']**2,rtol=1e-6) or not np.allclose(eps[safely_outside,col],spec['cladding_index']**2,rtol=1e-6):
                raise ValueError('Actual native aperture materials disagree with the guided terminal profile.')
        for axis,n in zip(('x','y'),(nx,ny)):
            if not np.allclose(a[k+'_'+axis+'_um'],(np.arange(n+1)-n/2)*spec['dx_um'],rtol=0,atol=1e-9):
                raise ValueError('Planar physical field coordinates have changed.')
        if not np.allclose(a[k+'_window_fs'],np.array([t['initial_window_steps'],t['steps']])*t['dt_fs'],rtol=1e-8,atol=1e-8):
            raise ValueError('Native acquisition times disagree with saved step counts.')
    frames,times=a['device_frames'],a['device_frame_times_fs']
    if frames.ndim!=3 or frames.shape[1:]!=(ny+1,nx+1) or len(frames)!=len(times) or not 1<=len(frames)<=15 or not np.all(np.diff(times)>0) or times[-1]>a['device_window_fs'][-1]+1e-8 or not np.isfinite(frames).all():
        raise ValueError('Native time-domain snapshots or timestamps are invalid.')
    for k,shape in [('ez',(ny+1,nx+1)),('hx',(ny,nx+1)),('hy',(ny+1,nx))]:
        v=a['device_final_'+k]
        if v.shape!=shape or not np.isfinite(v).all():raise ValueError('Invalid final staggered '+k+' field.')
    derived=reduce_measurements(a,cfg,spec)
    for k,val in derived.items():
        if a[k].shape!=val.shape or not np.allclose(a[k],val,rtol=1e-10,atol=1e-12,equal_nan=True):
            raise ValueError('Stored transfer or eligibility mask conflicts with native measurements: '+k)
    return a


def response(directory,frame=None,expected_config=None):
    from .archive_io import open_artifact
    with open_artifact(Path(directory)/'metadata.json') as f:m=json.load(f)
    cfg=m['config']
    if expected_config is not None and cfg!=expected_config:raise ValueError('Saved planar configuration differs from the submitted one.')
    a=read_arrays(directory,cfg,m)
    if frame is None:
        x=a['device_x_um']
        between=(x>=cfg['input_plane_x_um']) & (x<=cfg['output_plane_x_um'])
        frame=int(np.argmax(np.max(np.abs(a['device_frames'][:,:,between]),axis=(1,2))))
    if frame<0 or frame>=len(a['device_frames']):raise IndexError('Select a stored field snapshot.')
    safe=lambda value:float(value) if np.isfinite(value) else None
    rows=[]
    for j,v in enumerate(a['wavelength_um']):
        r,t=a['reflection'][j],a['transmission'][j];reasons=[]
        for key,ok in [('Weak incident reference',a['incident_fraction'][j]>=1e-4),('Ill-conditioned modal fit',a['maximum_condition'][j]<=1e4),
                       ('Single-mode reconstruction residual above 0.20',a['maximum_residual'][j]<=.20),('Time-window difference above 0.002',a['late_change'][j]<=.002)]:
            if not ok:reasons.append(key)
        rows.append(dict(wavelength_um=float(v),valid=bool(a['valid_bin'][j]),reasons=reasons,
            r_real=safe(r.real),r_imag=safe(r.imag),R=safe(abs(r)**2),r_phase_rad=safe(np.angle(r)) if a['reflection_phase_valid'][j] else None,
            t_real=safe(t.real),t_imag=safe(t.imag),T=safe(abs(t)**2),t_phase_rad=safe(np.angle(t)) if a['transmission_phase_valid'][j] else None,
            maximum_residual=safe(a['maximum_residual'][j]),condition=safe(a['maximum_condition'][j]),late_change=safe(a['late_change'][j]),
            analytic_reference_phase_error_rad=safe(a['reference_phase_error_rad'][j]),reference_center_modal_difference_rad=safe(a['center_modal_difference_rad'][j])))
    return dict(rows=rows,frame_index=frame,frame_times_fs=a['device_frame_times_fs'].tolist(),field_ez=a['device_frames'][frame].tolist(),
        x_um=a['device_x_um'].tolist(),y_um=a['device_y_um'].tolist(),cell_epsilon=a['device_epsilon'].tolist(),metadata=m)
