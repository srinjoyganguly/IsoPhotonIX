"""Gauge-aware Lorentz reciprocity tests using measured, unconjugated optical phasors."""
import numpy as np

from scripts.loaded_ring_direction_analysis import DX,regions
from scripts.upper_ring_network import normalized_modes

SIDES=('east','west')
PAIR_NAMES=((0,1),(0,2),(1,2))


def reaction(f,g,dx=DX):
    """Unconjugated E_f cross H_g minus E_g cross H_f, oriented in laboratory +y."""
    return .5*dx**2*np.sum(f[1]*g[2]-f[0]*g[3]-g[1]*f[2]+g[0]*f[3])


def weighted_cross(u,weight):
    return np.array([weight[0]*u[0,1],weight[1]*u[1,0]])


def terminal_reaction(outgoing0,incoming0,outgoing1,incoming1):
    return -2*np.sum(outgoing0*incoming1-incoming0*outgoing1)


def signed_measurement(cases,point,span,raw,ext,wi,crop,window,upper_port):
    weights=np.asarray([reaction(*span[s]) for s in SIDES]);scale=np.mean(abs(weights))
    direct={};res={}
    for i,j in PAIR_NAMES:
        pair=(cases[i],cases[j])
        direct[i,j]=sum(reaction(raw[pair[0]][s],raw[pair[1]][s]) for s in SIDES)
        if upper_port:
            ports=('upper_left','upper_right')
            channels=[np.array([ext[p][index][name][window,wi] for name in ports]) for p in pair for index in (2,3)]
            res[i,j]=terminal_reaction(*channels)
        else:res[i,j]=0j
    methods={}
    for label,field in [('power_form','flux_coefficients'),('positive_joint','positive_coefficients')]:
        fit=point['dual' if upper_port else 'bare'][label]
        if not fit['usable']:methods[label]=dict(usable=False);continue
        pairs={}
        for i,j in PAIR_NAMES:
            a,b=[np.array([[point['samples'][p][s][field][idx] for p in cases] for s in SIDES]) for idx in (0,1)]
            fitted=sum(weights*(a[:,i]*b[:,j]-b[:,i]*a[:,j]))
            norm=np.linalg.norm(a[:,i])*np.linalg.norm(a[:,j])*scale
            pairs[f'{i}-{j}']=dict(direct=direct[i,j],fitted=fitted,external=res[i,j],
                residual_fit_vs_direct=abs(fitted-direct[i,j])/norm,residual_direct_vs_exterior=abs(direct[i,j]-res[i,j])/norm)
        u=fit['U'];wc=weighted_cross(u,weights)
        det=np.linalg.det(fit['training_inputs']);t=res[0,1]/det
        check=abs(det*(wc[0]-wc[1])-pairs['0-1']['fitted'])/(abs(det)*scale)
        if check>1e-10:raise ValueError('Weighted reciprocal determinant identity failed.')
        corrected=abs(wc[0]-wc[1]-t)/scale
        methods[label]=dict(usable=True,pairs=pairs,weighted_cross=wc,external_correction=t,
            correction_abs=abs(t)/scale,corrected_transmission_mismatch=corrected,
            phase_rad=np.angle(wc[0]*wc[1].conj()),min_weighted_transmission=min(abs(wc))/scale,
            algebraic_identity_error=check)
    return dict(weights=weights,methods=methods)


def qualify(name,cases,points,refs,live,ext,wi,primary):
    details={};measured=[]
    for (crop,window),point in points.items():
        span={}
        for s in SIDES:
            modes=[regions(refs[s+'-'+sign][1],s,crop,window,wi) for sign in ('plus','minus')]
            span[s]=normalized_modes(*modes)[:,1]
        raw={case:{s:regions(live[case][1],s,crop,window,wi)[1]/ext[case][0][window,wi] for s in SIDES} for case in cases}
        detail=signed_measurement(cases,point,span,raw,ext,wi,crop,window,name=='dual')
        details[crop,window]=detail;measured.extend(detail['methods'].values())
    if not all(m['usable'] for m in measured):return dict(qualified=False,reason='unresolved incident or outgoing tangent'),details
    minw=min(min(abs(d['weights'])) for d in details.values());maxw=max(max(abs(d['weights'])) for d in details.values())
    raw=max(v['residual_direct_vs_exterior'] for m in measured for v in m['pairs'].values())
    field_error=max(v['residual_fit_vs_direct'] for m in measured for v in m['pairs'].values())
    corr=max(v['corrected_transmission_mismatch'] for v in measured);leak=max(v['correction_abs'] for v in measured)
    phase=max(abs(v['phase_rad']) for v in measured);amplitude=min(v['min_weighted_transmission'] for v in measured)
    gates=dict(primary_family=primary,unit_reaction=1.8<=minw and maxw<=2.2,field_reconstruction=field_error<=.04,
        direct_source_free_reaction=raw<=.05,corrected_weighted_transmission=corr<=.025,external_leakage_limit=leak<=.005,
        cross_phases_resolved=amplitude>.10 and phase<=.05)
    center=details[0,2]
    return dict(qualified=all(gates.values()),gates=gates,weight_magnitude_range=[minw,maxw],max_direct_reaction_residual=raw,
        max_direct_to_fit_reaction_residual=field_error,max_corrected_weighted_cross_mismatch=corr,worst_external_correction=leak,
        worst_resolved_weighted_phase_rad=phase,min_weighted_transmission_magnitude=amplitude,
        full_final_weights=center['weights'],full_final_weighted_transmissions=center['methods']['power_form']['weighted_cross'],
        full_final_reaction_pairs=center['methods']['power_form']['pairs']),details
