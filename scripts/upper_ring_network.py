"""Two-port identification and coherent validation in the signed curved-state basis."""
import numpy as np

from scripts.loaded_ring_direction_analysis import direction_result,group_error,norm_flux,power_form,healthy


def normalized_modes(forward,reverse):
    pf,pr=norm_flux(forward[1]),norm_flux(reverse[1])
    if not (pf>0>pr):raise ValueError('Reference states have invalid signed power.')
    return np.stack((forward/np.sqrt(pf),reverse/np.sqrt(-pr)))


def positive_joint(target,basis):
    """Two independent complex coefficients fitted with positive E/H norms on the outer planes."""
    design=[];obs=[]
    for block in (slice(0,2),slice(2,4)):
        values=target[[0,2]][:,block].ravel();scale=np.linalg.norm(values)
        if scale<=1e-25:return None,np.inf,np.inf
        obs.append(values/scale)
        design.append(np.column_stack([v[[0,2]][:,block].ravel()/scale for v in basis]))
    coef,_,rank,s=np.linalg.lstsq(np.vstack(design),np.concatenate(obs),rcond=1e-13)
    if rank<2 or min(s)<max(s)*1e-12:return None,np.inf,np.inf
    middle=np.einsum('i,icxz->cxz',coef,basis[:,1])
    return coef,float(max(s)/min(s)),group_error(target[1],middle)


def measure_tangent(field,plus,minus):
    try:basis=normalized_modes(plus,minus)
    except ValueError:return dict(usable=False,healthy=False)
    direct=direction_result(field,plus,minus)
    if not direct['usable']:return dict(usable=False,healthy=False)
    c=np.asarray(direct['coefficients_real_imag']);coefficients=c[:,0]+1j*c[:,1]
    other,condition,error=positive_joint(field,basis)
    positive_net=norm_flux(np.einsum('i,icxz->cxz',other,basis[:,1])) if other is not None else np.nan
    return dict(usable=other is not None,healthy=healthy(direct) and condition<=5 and error<=.17,
        direct_central_net=direct['poynting_net'],primary_central_reconstructed=direct['poynting_reconstructed'],
        positive_central_reconstructed=positive_net,
        flux_coefficients=coefficients,positive_coefficients=other,cross=power_form(basis[1,1],basis[0,1]),
        primary_heldout=direct['heldout_field_error'],primary_flux_error=direct['relative_signed_flux_error'],
        primary_gram_condition=direct['gram_condition'],primary_gram_overlap=direct['gram_cross_overlap'],
        positive_heldout=error,positive_condition=condition)


def projective_sine(a,b):
    n=np.linalg.norm(a)*np.linalg.norm(b)
    if n==0:return 0.
    return float(np.sqrt(max(0.,1-min(1.,abs(np.vdot(a,b))/n)**2)))


def passive_metric(u,cross):
    """Both local +y waves are incoming. Finite measured references need their interference term."""
    product=np.diag(cross)@u
    net=np.eye(2)-u.conj().T@u+product+product.conj().T
    return np.linalg.eigvalsh(net)


def identify(inputs,outputs,cross):
    a=np.array(inputs,complex);b=np.array(outputs,complex)
    if a.shape!=(2,2) or b.shape!=(2,2) or not np.isfinite(a).all() or not np.isfinite(b).all():
        return dict(usable=False,acquisition_gate=False,reason='unresolved input or invalid matrix')
    norm=np.linalg.norm(a,axis=0)
    if np.min(norm)<=1e-20:
        return dict(usable=False,acquisition_gate=False,reason='unresolved input or invalid matrix')
    values=np.linalg.svd(a,compute_uv=False);unit=np.linalg.svd(a/norm,compute_uv=False)
    if min(values)<1e-12*max(values) or min(unit)<1e-12*max(unit):
        return dict(usable=False,acquisition_gate=False,reason='linearly dependent drives')
    cond=float(max(values)/min(values));cunit=float(max(unit)/min(unit))
    # Right solve, never form an explicit inverse or fill an unmeasured matrix column.
    u=np.linalg.solve(a.T,b.T).T
    eig=passive_metric(u,cross)
    return dict(usable=True,U=u,passivity_eigenvalues=eig,raw_condition=cond,unit_column_condition=cunit,
        incident_normalized_input_norm=norm,algebraic_residual=float(np.linalg.norm(u@a-b)/np.linalg.norm(a)),
        acquisition_gate=bool(cond<=8 and cunit<=5 and min(norm)>=.1),passivity_gate=bool(min(eig)>=-.05))


def holdout(u,a,b,training):
    norm=np.linalg.norm(a)
    if not np.isfinite(norm) or norm<=1e-20 or not np.isfinite(b).all():
        return dict(qualified=False,reason='unresolved held-out input or output')
    prediction=u@a
    residual=np.linalg.norm(prediction-b)/norm
    dp=max(abs(abs(prediction)**2-abs(b)**2))/norm**2
    rays=[projective_sine(a,v) for v in training.T]
    return dict(qualified=bool(min(rays)>=.04 and residual<=.05 and dp<=.025 and norm>=.10),
        measured=b,prediction=prediction,norm=float(norm),sine_distance_to_training=rays,
        complex_error_per_input=float(residual),max_power_error_per_input=float(dp))


def complex_list(a):
    a=np.asarray(a)
    return np.stack((a.real,a.imag),axis=-1).tolist()
