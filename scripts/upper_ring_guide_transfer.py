"""Observed upper-guide transfer and signed energy balance for two tangent illuminations."""
import numpy as np

from scripts.upper_ring_network import holdout

PORTS=('upper_left','upper_right')
DRIVES=('dual-left','dual-right')


def curved_metric(u,cross):
    part=np.diag(cross)@u
    return np.eye(2)-u.conj().T@u+part+part.conj().T


def external_transfer(a,outputs):
    return np.linalg.solve(a.T,outputs.T).T


def one(point,ext,window,k,method):
    ufit=point['dual'][method]
    if not ufit['usable']:return dict(usable=False)
    a=ufit['training_inputs'];u=ufit['U'];remote='dual-notch-left'
    h=ufit['holdout']['input']
    vectors=[];validations=[]
    for idx in (2,3):
        y=np.array([[ext[d][idx][p][window,k] for d in DRIVES] for p in PORTS])
        m=external_transfer(a,y);vectors.append(m)
        held=np.array([ext[remote][idx][p][window,k] for p in PORTS])
        validations.append(holdout(m,h,held,a))
    out,into=vectors;q=curved_metric(u,point['g_cross'])
    residual=q-out.conj().T@out+into.conj().T@into
    signed_errors=[];direct_errors=[]
    for column,role in enumerate(DRIVES):
        v=a[:,column];net=np.vdot(v,q@v).real
        suff='primary_central_reconstructed' if method=='power_form' else 'positive_central_reconstructed'
        direct=sum(d['direct_central_net'] for d in point['samples'][role].values())
        checked=sum(d[suff] for d in point['samples'][role].values())
        scale=np.vdot(v,v).real
        signed_errors.append(abs(net-checked)/scale);direct_errors.append(abs(net-direct)/scale)
    raw=[]
    for i in range(2):
        raw.append(dict(same_tangent_power=abs(u[i,i])**2,other_tangent_power=abs(u[1-i,i])**2,
            upper_left_right_outgoing_powers=abs(out[:,i])**2,upper_left_right_incoming_powers=abs(into[:,i])**2,
            coherent_interference=2*np.real(point['g_cross'][i]*u[i,i]),signed_upper_inflow=q[i,i].real,
            signed_uncollected=residual[i,i].real))
    return dict(usable=True,Cout=out,Cin=into,Q=q,uncollected=residual,
        min_residual_eigenvalue=min(np.linalg.eigvalsh(residual)),max_upper_incoming_unit_power=np.linalg.norm(into,ord=2)**2,
        heldout_outgoing=validations[0],heldout_incoming=validations[1],signed_algebraic_error=max(signed_errors),
        direct_vs_reconstructed_error_per_input=max(direct_errors),unit_incidence_power=raw)


def qualify(points,ext,k,dual_primary):
    full={slot:{name:one(p,ext,slot[1],k,name) for name in ('power_form','positive_joint')} for slot,p in points.items()}
    cases=[v for row in full.values() for v in row.values()]
    if not all(v['usable'] for v in cases):return dict(qualified=False,reason='Unresolved tangent illumination matrix'),full
    core=full[0,2]['power_form'];alternate=max(np.max(abs(r['positive_joint']['Cout']-r['power_form']['Cout'])) for r in full.values())
    spread=0.
    for method in ('power_form','positive_joint'):
        a=np.asarray([row[method]['Cout'] for row in full.values()])
        spread=max(spread,float(np.max(abs(a[:,None]-a[None,:]))))
    lo=min(r['min_residual_eigenvalue'] for r in cases)
    incoming=max(r['max_upper_incoming_unit_power'] for r in cases)
    held={s:max(r[s]['complex_error_per_input'] for r in cases) for s in ('heldout_outgoing','heldout_incoming')}
    equal=max(r['signed_algebraic_error'] for r in cases)
    gates=dict(primary_dual=dual_primary,resolved_next_drive=all(r[s]['qualified'] for r in cases for s in held),
               alternate_agreement=alternate<=.025,window_and_aperture=spread<=.035,small_external_incoming=incoming<=.005,
               signed_energy=lo>=-.08,physically_signed_interference=equal<=1e-10)
    return dict(qualified=all(gates.values()),gates=gates,Cout=core['Cout'],Cin=core['Cin'],uncollected=core['uncollected'],
        min_residual_eigenvalue=lo,worst_upper_incoming_unit_power=incoming,max_method_change=alternate,max_window_change=spread,
        max_holdout_complex_error=held,max_signed_power_algebraic_error=equal,unit_incidence_power=core['unit_incidence_power'],
        worst_direct_vs_reconstructed_net_error_per_input=max(r['direct_vs_reconstructed_error_per_input'] for r in cases)),full
