"""Read and cross-check archived physical axes, complex fields, power and phase masks."""
import json
import math
from pathlib import Path
import numpy as np
from .archive_io import open_artifact
from .scalar_wave_model import physical,LIMITS
from .scalar_wave_solver import launch


def read_arrays(directory,cfg,meta):
    spec=physical(cfg);nx,ny=spec['grid_xy'];nz=spec['planes']
    if (meta.get('solver')!='angular-spectrum' or meta.get('device')!=cfg['device'] or
        (cfg['device']=='gpu' and 'NVIDIA' not in meta.get('actual_device','').upper()) or
        (cfg['device']=='cpu' and meta.get('actual_device')!='CPU / NumPy') or
        meta.get('geometry_summary')!=spec or meta.get('precision')!='complex128'):
        raise ValueError('Saved scalar-wave solver, physical grid or actual target differs from the project.')
    timing=meta['timings'];plane_times=timing['per_plane_wall_seconds']
    if (timing.get('synchronized_fft_batches')!=spec['fft_count'] or len(plane_times)!=nz or
        not all(math.isfinite(v) and v>=0 for v in plane_times) or not timing['synchronized_fft_wall_seconds']>0):
        raise ValueError('Invalid native transform timing evidence.')
    with open_artifact(Path(directory)/'arrays.npz') as f,np.load(f,allow_pickle=False) as a:
        data={name:a[name] for name in a.files}
    x,y,field0,pupil=launch(cfg,spec)
    if not (np.array_equal(data['x_um'],x) and np.array_equal(data['y_um'],y) and np.array_equal(data['distance_um'],cfg['distances_um'])):
        raise ValueError('Scalar-wave spatial coordinates differ from the physical bench.')
    u=data['field_complex'];mask=data['phase_valid'];qualified=data['plane_qualified']
    if (u.shape!=(nz,ny,nx) or u.dtype!=np.complex128 or not np.isfinite(u).all() or mask.shape!=u.shape or mask.dtype!=bool or
        qualified.shape!=(nz,) or qualified.dtype!=bool or not np.array_equal(u[0],field0) or not np.array_equal(pupil,data['pupil_amplitude'])):
        raise ValueError('Invalid measured scalar-wave fields, pupil or validity mask.')
    rows=meta['planes'];dx,dy=spec['pitch_xy_um']
    # Parseval gives the whole padded plane and forward flux independently of its cropped archive.
    px,py=spec['padded_grid_xy']
    spectrum_power=np.abs(np.fft.fft2(field0,s=(py,px)))**2
    k=cfg['medium_index']/cfg['wavelength_um']
    frequency_squared=np.fft.fftfreq(px,dx)[None,:]**2+np.fft.fftfreq(py,dy)[:,None]**2
    kz=np.sqrt((k*k-frequency_squared).astype(complex))
    weight=dx*dy/(px*py)
    flux=float(np.sum(spectrum_power*kz.real/k)*weight)
    input_intensity=float(spectrum_power.sum()*weight)
    if len(rows)!=nz:raise ValueError('The number of returned observation planes is inconsistent.')
    for plane,(z,row) in enumerate(zip(cfg['distances_um'],rows,strict=True)):
        power=abs(u[plane])**2
        crop=float(power.sum()*dx*dy);total=row['full_integrated_intensity']
        expected_full=float(np.sum(spectrum_power*np.exp(-4*np.pi*z*kz.imag))*weight)
        if (not math.isclose(total,expected_full,rel_tol=5e-11) or
            not math.isclose(row['axial_scalar_flux'],flux,rel_tol=5e-11) or
            not math.isclose(row['normalized_cropped_intensity'],crop/input_intensity,rel_tol=5e-11) or
            not math.isclose(row['relative_axial_flux_drift'],(row['axial_scalar_flux']-flux)/flux,abs_tol=5e-11)):
            raise ValueError('Stored whole-plane intensity or forward axial flux disagrees with the launch spectrum.')
        keys=('near_nyquist_fraction','undersampled_transfer_fraction','padded_edge_fraction','launch_edge_fraction','evanescent_spectral_fraction')
        if not (all(0<=row[k]<=1+1e-10 for k in keys) and total>0 and row['axial_scalar_flux']>0):
            raise ValueError('Stored spectral support and diffraction power must be finite and physical.')
        ok=(row['near_nyquist_fraction']<=LIMITS['maximum_near_nyquist_spectral_fraction'] and
            row['undersampled_transfer_fraction']<=LIMITS['maximum_unresolved_spectral_fraction'] and
            row['padded_edge_fraction']<=LIMITS['maximum_padded_edge_intensity_fraction'] and
            row['launch_edge_fraction']<=LIMITS['maximum_source_edge_intensity_fraction'])
        fraction=crop/total
        ix=power.sum(axis=0);iy=power.sum(axis=1)
        mx=ix@x/ix.sum();my=iy@y/iy.sum()
        widths=[2*np.sqrt(ix@(x-mx)**2/ix.sum()),2*np.sqrt(iy@(y-my)**2/iy.sum())]
        if (row['distance_um']!=z or row['scene_z_um']!=spec['source_plane_z_um']+z or
            not np.isclose(row['cropped_integrated_intensity'],crop,rtol=1e-11,atol=1e-16) or
            not np.isclose(row['captured_fraction'],fraction,rtol=1e-11,atol=1e-16) or
            not -1e-12<=fraction<=1+1e-10 or row['qualified']!=ok or qualified[plane]!=ok or
            row['moments_qualified']!=(ok and fraction>=LIMITS['minimum_cropped_fraction_for_beam_moments']) or
            not np.allclose(row['centroid_xy_um'],[mx,my],rtol=1e-11,atol=1e-12) or
            not np.allclose(row['second_moment_radius_xy_um'],widths,rtol=1e-11,atol=1e-12) or
            not np.array_equal(mask[plane],(power>power.max()*LIMITS['phase_relative_intensity_floor'])&ok)):
            raise ValueError('Stored scalar-wave diagnostics or physical phase masks differ from the measured fields.')
    extra_names={'aberration_opd_waves','ideal_focal_field'}
    if cfg.get('aberration'):
        from .pupil_aberration import ideal_config,opd_waves,measurements
        from .scalar_wave_solver import _solve
        if not extra_names<=set(data) or 'aberration' not in meta:raise ValueError('Missing matched optical reference or wavefront error.')
        ideal=ideal_config(cfg)
        ref,ref_rows,_=_solve(ideal,physical(ideal),np)
        idx=cfg['distances_um'].index(cfg['focal_length_um'])
        ideal_field=data['ideal_focal_field'];opd=data['aberration_opd_waves']
        focal_cfg={**cfg,'distances_um':[0.,cfg['focal_length_um']]}
        actual_focal,actual_rows,_=_solve(focal_cfg,physical(focal_cfg),np)
        predicted=actual_focal['field_complex'][-1]
        if (ideal_field.shape!=(ny,nx) or ideal_field.dtype!=np.complex128 or opd.dtype!=np.float64 or
                not np.array_equal(opd,opd_waves(cfg,x,y,pupil)) or
                not np.allclose(ideal_field,ref['field_complex'][-1],rtol=1e-10,atol=5e-12*abs(ideal_field).max()) or
                not np.allclose(u[idx],predicted,rtol=1e-10,atol=5e-12*abs(predicted).max())):
            raise ValueError('Stored matched focal field or optical path error disagrees with the specified input pupil.')
        expected=measurements(cfg,x,y,pupil,opd,u[idx],ideal_field,rows[idx],ref_rows[-1])
        expected['ideal_focal_quality']=ref_rows[-1]
        def same(a,b):
            if isinstance(b,dict):return isinstance(a,dict) and a.keys()==b.keys() and all(same(a[k],v) for k,v in b.items())
            if isinstance(b,list):return isinstance(a,list) and len(a)==len(b) and all(same(i,j) for i,j in zip(a,b))
            if isinstance(b,(float,np.floating)):return type(a) in (int,float) and math.isclose(a,b,rel_tol=1e-10,abs_tol=5e-12)
            return type(a)==type(b) and a==b
        if not same(rows[idx],actual_rows[-1]):raise ValueError('Declared focal-plane sampling metrics differ from the specified optical pupil.')
        if not same(meta['aberration'],expected):raise ValueError('Saved Strehl, pupil RMS or sampling qualification is inconsistent.')
    elif extra_names & set(data) or 'aberration' in meta:
        raise ValueError('A matched pupil result requires an explicit aberration configuration.')
    return data


def response(directory,plane=0,samples=128,expected_config=None):
    root=Path(directory);meta=json.loads((root/'metadata.json').read_bytes());cfg=meta['config']
    if expected_config is not None and cfg!=expected_config:raise ValueError('Completed job settings and output differ.')
    data=read_arrays(root,cfg,meta)
    if not 0<=plane<len(data['distance_um']) or not 16<=samples<=512:raise IndexError('Choose a stored plane and 16–512 preview samples per axis.')
    def sampled(axis):
        n=len(axis)
        if n<=samples:return np.arange(n)
        # Keep the exact centre sample as well as both physical edges.
        return np.unique(np.r_[np.round(np.linspace(0,n-1,samples-1)).astype(int),n//2])
    xx,yy=sampled(data['x_um']),sampled(data['y_um']);sel=np.ix_(yy,xx);u=data['field_complex'][plane][sel]
    extra={}
    if 'aberration' in meta:
        ideal=data['ideal_focal_field'][sel]
        extra={'aberration':{**meta['aberration'],'opd_waves':data['aberration_opd_waves'][sel].tolist(),
                'ideal_focal_real':ideal.real.tolist(),'ideal_focal_imag':ideal.imag.tolist()}}
    return dict(plane=plane,**extra,distances_um=data['distance_um'].tolist(),x_um=data['x_um'][xx].tolist(),y_um=data['y_um'][yy].tolist(),
                full_grid_xy=meta['geometry_summary']['grid_xy'],sample_indices_x=xx.tolist(),sample_indices_y=yy.tolist(),
                field_real=u.real.tolist(),field_imag=u.imag.tolist(),phase_valid=data['phase_valid'][plane][sel].tolist(),
                input_pupil=data['pupil_amplitude'][sel].tolist(),summary=meta['planes'][plane],all_planes=meta['planes'],
                actual_device=meta['actual_device'],precision=meta['precision'],timings=meta['timings'],limits=dict(LIMITS),convention=meta['convention'])
