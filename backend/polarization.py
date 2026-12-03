"""Polarization of one coherently oscillating vector field at a single physical point."""
import math
import numpy as np

C_UM_PER_FS = 0.299792458
PLANES = {'xy': (0, 1, '+z'), 'xz': (0, 2, '−y'), 'yz': (1, 2, '+x')}
LIMITS = {'minimum_cycles': 4., 'minimum_samples_per_cycle': 8.,
          'maximum_relative_residual': .05, 'maximum_half_window_phasor_drift': .05,
          'minimum_projected_power_fraction': 1e-8, 'minimum_fit_signal_fraction': 1e-8,
          'maximum_azimuth_circularity_projection': .02}
CONVENTION = ('E_j(t) = d_j + Re[a_j exp(−iω(t−t₀))]. S₃ = 2 Im(conj(a₁) a₂). '
              'Positive S₃ denotes temporal rotation from the first axis toward the second, '
              'viewed from the positive oriented plane normal toward the origin.')


def _fit(t, fields, omega, origin):
    phase=omega*(t-origin)
    design=np.column_stack((np.ones(len(t)),np.cos(phase),np.sin(phase)))
    coef,_,rank,_=np.linalg.lstsq(design,fields,rcond=None)
    if rank!=3:
        return None
    return coef[0],coef[1]+1j*coef[2],design@coef


def analyze_trace(trace,*,plane,start_fs,stop_fs):
    """Fit the source-frequency phasor with a DC term and compare two disjoint time windows.

    The two-axis ellipse describes the coherent harmonic in the specified plane. It
    does not estimate partial coherence, radiation direction, or a far-field mode.
    """
    if plane not in PLANES:
        raise ValueError('Choose the ordered xy, xz or yz plane.')
    if list(trace.get('field_components',[]))!=['Ex','Ey','Ez']:
        raise ValueError('Expected native Ex, Ey, Ez field samples in scene coordinates.')
    t=np.asarray(trace['times_fs'],float)
    field=np.asarray(trace['electric'],float)
    wavelength=trace['wavelength_um']
    if (t.ndim!=1 or not 2<=len(t)<=16384 or field.shape!=(len(t),3) or not np.isfinite(field).all()
        or not np.isfinite(t).all() or not np.all(np.diff(t)>0)):
        raise ValueError('Expected finite vector fields on a strictly increasing physical time grid.')
    if np.max(np.abs(field))>1e140:
        raise ValueError('Stored field magnitudes exceed the supported numerical range.')
    for key,value in [('wavelength',wavelength),('start',start_fs),('stop',stop_fs)]:
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
            raise ValueError('Supply a finite '+key+' in the declared physical units.')
    if wavelength<=0 or not t[0]<=start_fs<stop_fs<=t[-1]:
        raise ValueError('Use positive wavelength and a time window within the saved samples.')
    i,j,normal=PLANES[plane]
    keep=(t>=start_fs)&(t<=stop_fs);sample=t[keep];e=field[keep];period=wavelength/C_UM_PER_FS
    report={'schema':'isophotonix-point-polarization','schema_version':1,'status':'inconclusive',
            'plane':plane,'axes':['E'+plane[0],'E'+plane[1]],'normal':normal,'convention':CONVENTION,
            'wavelength_um':wavelength,'period_fs':period,'probe_um':trace.get('position_um'),
            'source_um':trace.get('source_um'),'requested_window_fs':[start_fs,stop_fs],
            'sampled_window_fs':[float(sample[0]),float(sample[-1])] if len(sample) else None,
            'sample_count':len(sample),'limits':dict(LIMITS),'diagnostics':{},'failed_gates':[],'ellipse':None}
    diagnostic=report['diagnostics'];fails=report['failed_gates']
    cycles=float((sample[-1]-sample[0])/period) if len(sample)>=2 else 0.
    min_density=float(period/np.max(np.diff(sample))) if len(sample)>=2 else 0.
    diagnostic.update(sampled_cycles=cycles,minimum_samples_per_cycle=min_density)
    if cycles+1e-10<LIMITS['minimum_cycles']:fails.append('time_window_too_short')
    if min_density+1e-10<LIMITS['minimum_samples_per_cycle']:fails.append('undersampled_waveform')
    if fails:return report
    origin=float(sample[0]);omega=2*np.pi/period;mid=(sample[0]+sample[-1])/2
    halves=(sample<mid,sample>=mid)
    full=_fit(sample,e,omega,origin)
    pair=[_fit(sample[m],e[m],omega,origin) for m in halves]
    if full is None or any(part is None for part in pair):
        fails.append('unresolved_harmonic_basis')
        return report
    dc,phasor,predicted=full
    projected=phasor[[i,j]]
    plane_norm=float(np.linalg.norm(projected))
    full_norm=float(np.linalg.norm(phasor))
    signal_ref=float(np.max(np.linalg.norm(e,axis=1)))
    fraction=(plane_norm/full_norm)**2 if full_norm>0 else 0.
    diagnostic.update(time_origin_fs=origin,projected_power_fraction=fraction,
                      projected_fit_signal_fraction=plane_norm/signal_ref if signal_ref>0 else 0.)
    if fraction<LIMITS['minimum_projected_power_fraction'] or plane_norm<=LIMITS['minimum_fit_signal_fraction']*signal_ref:
        fails.append('unresolved_projected_harmonic')
        return report
    ac=e[:,[i,j]]-np.mean(e[:,[i,j]],axis=0)
    residual=float(np.linalg.norm((predicted-e)[:,[i,j]])/np.linalg.norm(ac)) if np.any(ac) else 1.
    phasor_change=float(np.linalg.norm((pair[0][1]-pair[1][1])[[i,j]])/plane_norm)
    diagnostic.update(relative_fit_residual=residual,relative_half_window_phasor_drift=phasor_change)
    if residual>LIMITS['maximum_relative_residual']:fails.append('nonharmonic_residual')
    if phasor_change>LIMITS['maximum_half_window_phasor_drift']:fails.append('phasor_drift')
    if fails:return report
    first,second=projected/plane_norm
    s1=float(abs(first)**2-abs(second)**2)
    s2=float(2*(first.conjugate()*second).real)
    s3=float(2*(first.conjugate()*second).imag)
    chi=.5*math.atan2(s3,math.hypot(s1,s2))
    azimuth=(math.degrees(.5*math.atan2(s2,s1))+90)%180-90
    if math.hypot(s1,s2)<=LIMITS['maximum_azimuth_circularity_projection']:
        azimuth=None
    report['ellipse']={'dc_projected':dc[[i,j]].tolist(),'phasor_real':projected.real.tolist(),'phasor_imag':projected.imag.tolist(),
        'S0_field_squared':plane_norm**2,'normalized_stokes':[s1,s2,s3],
        'poincare_radius':math.sqrt(s1*s1+s2*s2+s3*s3),'signed_minor_major':math.tan(chi),
        'ellipticity_angle_deg':math.degrees(chi),'major_axis_azimuth_deg':azimuth}
    report['status']='qualified'
    return report
