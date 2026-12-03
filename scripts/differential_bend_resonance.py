"""First-order full-ring implications of half-circle phase without fitting a resonance."""
from itertools import product

import numpy as np


def limits(values):
    v=np.asarray(values,float)
    return [float(v.min()),float(v.max())]


def secant_delays(waves,center,ratio):
    """Finite differences over two nested measured bands; no slope fit or interpolation."""
    k=2*np.pi/waves
    result={}
    for halfspan in (.001,.002):
        i=int(np.argmin(abs(waves-(center-halfspan))))
        j=int(np.argmin(abs(waves-(center+halfspan))))
        if not waves[i]<center<waves[j]:continue
        phase=np.unwrap(np.angle(ratio[i:j+1]))
        result[(float(waves[i]),float(waves[j]))]=2*float((phase[-1]-phase[0])/(k[j]-k[i]))
    return result


def shift_bounds(wave,phases,tau):
    if min(tau)<=0:return {}
    return {key:limits([1000*wave**2*phi/(2*np.pi*t)
                        for phi,t in product(limits(vals),limits(tau))]) for key,vals in phases.items()}


def resonance_sensitivity(vendor,radius,cases,centres,waves,local,winding):
    length=np.pi*radius
    rows=[]
    for i in centres:
        placements={}
        all_phases={name:[] for name in ('total','straight','curvature_excess')}
        delays=[];secants=[];bands=set()
        qualified=bool(local[i] and winding[i])
        for placement in ('nominal','moved'):
            low,high=[cases[vendor,r,placement] for r in (20,24)]
            qualified &= bool(low['conditional_branch'][i] and high['conditional_branch'][i]
                              and low['winding'][i]==high['winding'][i])
            def components(a,b):
                total=float(np.angle(b['ratio'][i]*np.conj(a['ratio'][i])))
                straight=float(length*(b['straight_beta'][i]-a['straight_beta'][i]))
                return {'total':2*total,'straight':2*straight,'curvature_excess':2*(total-straight)}
            final=components(low['window_samples'][-1],high['window_samples'][-1])
            changes={}
            for label,value in final.items():
                # Independent finite integration choice on each mesh. Include original as
                # well as replaced longer acquisitions. Compare like terminal placements only.
                all_low=low['native_initial_windows']+low['window_samples']
                all_high=high['native_initial_windows']+high['window_samples']
                samples=[components(a,b)[label] for a,b in product(all_low,all_high)]
                changes[label]=limits(samples)
                all_phases[label].extend(samples)
            local_delays=[2*float(s['delay_um_c']) for case in (low,high)
                          for s in case['native_initial_windows']+case['window_samples']]
            delays.extend(local_delays)
            local_secants=[]
            for record in (low,high):
                for sample in record['native_initial_windows']+record['window_samples']:
                    v=secant_delays(waves,waves[i],sample['ratio'])
                    local_secants.extend(v.values());bands.update(v)
            secants.extend(local_secants)
            placements[placement]={'final_full_ring_phase_delta_rad':final,
                                   'window_full_ring_delta_ranges_rad':changes,
                                   'local_secant_full_ring_delay_fs_range':limits(np.asarray(local_secants)/.299792458) if local_secants else None,
                                   'full_ring_group_delay_fs_range':limits(np.asarray(local_delays)/.299792458)}
        tau_range=limits(delays)
        if tau_range[0]<=0:
            qualified=False
        nm_range=shift_bounds(waves[i],all_phases,tau_range)
        rows.append({'wavelength_um':float(waves[i]),'placements':placements,
                     'signed_24_minus_20_full_ring_delta_ranges_rad':{k:limits(v) for k,v in all_phases.items()},
                     'full_ring_group_delay_fs_range':limits(np.asarray(delays)/.299792458),
                     'signed_first_order_resonance_displacement_nm_ranges':nm_range,
                     'no_line_fit_check':{'wavelength_endpoint_pairs_um':sorted(bands),
                         'full_ring_delay_fs_range':limits(np.asarray(secants)/.299792458) if secants else None,
                         'signed_first_order_resonance_displacement_nm_ranges':shift_bounds(waves[i],all_phases,secants) if secants else {},
                         'method':'Direct signed endpoint phase differences divided by the measured wavenumber difference; nested approximately +/-1 and +/-2 nm bands centered on this wavelength. No fitted line, interpolation or vendor alignment.'},
                     'local_and_conditional_order_checks':qualified})
    return {'model':'A round trip made of two identical measured differential half circles, with the same mode/order and without bus coupling. Twice the 270/90 tangent phase change is partitioned into the independently measured straight contribution and its residual. With positive phase dPhi/dk, the first-order displacement is lambda^2*dPhi/(2*pi*c*tau) at fixed order. Delay comes from the measured phase derivative versus vacuum wavenumber near 1550 nm. No published resonance was fitted. Curvature excess includes finite-grid, residual transition and reflector effects.',
            'uncertainty':'Observed systematic envelope over both terminal placements, independently chosen 80/90/100% windows on each mesh, original and selected extended acquisitions, and extreme measured delays. Envelope is neither a confidence interval nor a bound on unmeasured finer-grid error, coupler phase, model dispersion or loaded-ring resonance. Signed contributions at the same sampled point add exactly; separate extrema need not coincide.',
            'rows':rows}
