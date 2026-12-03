"""Primary astigmatism, sampled wavefront error and matched nominal-focal-plane Strehl for a clear circular pupil."""
import math
import numpy as np

KIND='primary-astigmatism'


def admit(cfg,dx,dy):
    a=cfg.get('aberration')
    if a is None:return
    if (not isinstance(a,dict) or set(a)!={'kind','rms_waves','axis_deg'} or a['kind']!=KIND
            or any(type(a[k]) not in (int,float) or not math.isfinite(a[k]) for k in ('rms_waves','axis_deg'))
            or not -.30<=a['rms_waves']<=.30 or not -180.<=a['axis_deg']<=180.):
        raise ValueError('Choose primary astigmatism, signed RMS coefficient within ±0.30 waves and an axis within ±180 degrees.')
    if cfg['source_type']!='uniform' or cfg['aperture']!='circle' or cfg['focal_length_um'] is None:
        raise ValueError('A matched astigmatism study requires uniform illumination, a circular pupil and a thin lens.')
    radius=cfg['aperture_width_um']/2;f=cfg['focal_length_um'];pitch=max(dx,dy)
    if f not in cfg['distances_um']:raise ValueError('Include the nominal focal distance as an observation plane for matched Strehl.')
    if radius/f>.2:raise ValueError('The scalar thin-lens qualification requires pupil radius / focal length ≤ 0.20.')
    if 2*radius/pitch<24:raise ValueError('Resolve the clear pupil diameter with at least 24 samples on each axis for RMS wavefront error.')
    # Bound each transverse derivative of the total pupil phase at the illuminated edge.
    cycles_per_um=cfg['medium_index']*radius/(cfg['wavelength_um']*f)+2*abs(a['rms_waves'])*math.sqrt(6.)/radius
    if 2*cycles_per_um*pitch>=1:raise ValueError('Combined lens and astigmatism phase exceeds transverse Nyquist.')


def opd_waves(cfg,x,y,pupil):
    c=cfg['aberration'];angle=np.deg2rad(2*c['axis_deg']);radius=cfg['aperture_width_um']/2
    xx=x[None,:]/radius;yy=y[:,None]/radius
    zernike=np.sqrt(6.)*((xx**2-yy**2)*np.cos(angle)+2*xx*yy*np.sin(angle))
    return np.where(pupil>0,c['rms_waves']*zernike,0.)


def ideal_config(cfg):
    ideal=dict(cfg);ideal.pop('aberration');ideal['distances_um']=[0.,cfg['focal_length_um']]
    return ideal


def measurements(cfg,x,y,pupil,opd,actual_field,ideal_field,actual_quality,ideal_quality):
    wave=cfg['wavelength_um'];a=cfg['aberration'];rms=abs(a['rms_waves'])
    mean=float(np.sum(pupil*opd)/pupil.sum())
    sampled=float(np.sqrt(np.sum(pupil*(opd-mean)**2)/pupil.sum()))
    ac=abs(actual_field)**2;ref=abs(ideal_field)**2
    j0,i0=len(y)//2,len(x)//2
    j,i=np.unravel_index(np.argmax(ac),ac.shape)
    jr,ir=np.unravel_index(np.argmax(ref),ref.shape)
    dx,dy=float(x[1]-x[0]),float(y[1]-y[0])
    fwhm=1.028*(wave/cfg['medium_index'])*cfg['focal_length_um']/cfg['aperture_width_um']
    checks={'field_plane':bool(actual_quality['qualified']),'ideal_plane':bool(ideal_quality['qualified']),
        'captured_power':min(actual_quality['captured_fraction'],ideal_quality['captured_fraction'])>=.95,
        'interior_peaks':all(0<index<length-1 for index,length in [(i,len(x)),(j,len(y)),(ir,len(x)),(jr,len(y))]),
        'airy_fwhm_sampling':fwhm/max(dx,dy)>=4.,
        'pupil_rms_sampling':abs(sampled-rms)<=.03*rms+1e-15,
        'positive_reference':bool(ref.max()>0 and ref[j0,i0]>0)}
    qualified=all(checks.values())
    return {'mode':KIND,'axis_deg':float(a['axis_deg']),'signed_coefficient_waves':float(a['rms_waves']),
        'nominal_rms_waves':rms,'sampled_rms_waves':sampled,'sampled_rms_opd_um':sampled*wave,'pupil_mean_waves':mean,
        'nominal_focal_distance_um':cfg['focal_length_um'],'focal_plane_index':cfg['distances_um'].index(cfg['focal_length_um']),
        'sampled_focal_peak_xy_um':[float(x[i]),float(y[j])],'ideal_sampled_peak_xy_um':[float(x[ir]),float(y[jr])],
        'on_axis_intensity':float(ac[j0,i0]),'ideal_on_axis_intensity':float(ref[j0,i0]),
        'peak_intensity':float(ac[j,i]),'ideal_peak_intensity':float(ref[jr,ir]),
        'on_axis_strehl':float(ac[j0,i0]/ref[j0,i0]) if qualified else None,
        'peak_strehl':float(ac[j,i]/ref[jr,ir]) if qualified else None,
        'ideal_captured_fraction':float(ideal_quality['captured_fraction']),'actual_captured_fraction':float(actual_quality['captured_fraction']),
        'airy_fwhm_samples_on_coarsest_axis':fwhm/max(dx,dy),'checks':checks,'qualified':qualified,
        'scope':'Both ratios use independent fields with equal incident pupil power at the declared focal plane. The peak is the maximum sampled inside that transverse image; no axial refocus or peak interpolation.'}
