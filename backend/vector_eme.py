"""Overlap tracking and bidirectional tangential-field matching for full-vector guide modes."""
import numpy as np
from .eme_engine import Matching, propagation


def _columns(modes):
    return tuple(np.column_stack([m[key][1:].ravel() for m in modes]) for key in ('E','H'))


def track_modes(previous, current):
    """Match fields by a scale-invariant joint overlap; preserve ambiguity for degenerate modes."""
    from scipy.optimize import linear_sum_assignment
    def normalized(modes):
        e,h=_columns(modes)
        return np.vstack((e/np.linalg.norm(e,axis=0),h/np.linalg.norm(h,axis=0)))/np.sqrt(2)
    left,right=normalized(previous),normalized(current)
    if left.shape[0]!=right.shape[0] or left.shape[1]!=right.shape[1]:
        raise ValueError('Mode tracking requires identical native meshes and equal basis dimension.')
    gram=left.conj().T@right;overlap=np.abs(gram)
    x,y=linear_sum_assignment(-overlap)
    index=y[np.argsort(x)];cols=np.arange(len(index));confidence=overlap[cols,index]
    runner=np.max(np.where(np.arange(len(index))[None,:]==index[:,None],0.,overlap),axis=1)
    def degeneracy(modes):
        indices=np.array([m['n_eff'] for m in modes]);delta=abs(indices[:,None]-indices[None,:])
        np.fill_diagonal(delta,np.inf)
        return np.min(delta,axis=1)<=1e-6*np.maximum(1.,abs(indices))
    unstable=(confidence<.7)|((confidence-runner)<.05)|degeneracy(previous)|degeneracy(current)[index]
    q0,_=np.linalg.qr(left);q1,_=np.linalg.qr(right)
    cosines=np.clip(np.linalg.svd(q0.conj().T@q1,compute_uv=False),0,1)
    return dict(indices=index.tolist(),overlaps=confidence.tolist(),ambiguous=unstable.tolist(),
                gauge_rotation=-np.angle(gram[cols,index]),subspace_cosines=cosines.tolist())


def _interface(left,right,projection):
    el,hl=_columns(left);er,hr=_columns(right)
    # Forward and backward port modes have the same tangential E, opposite tangential H.
    # Balance the units of the E and H rows once per interface, for all excitations.
    se=np.sqrt(np.linalg.norm(el)**2+np.linalg.norm(er)**2)
    sh=np.sqrt(np.linalg.norm(hl)**2+np.linalg.norm(hr)**2)
    coeff=np.block([[el/se,-er/se],[-hl/sh,-hr/sh]])
    drive=np.block([[-el/se,er/se],[-hl/sh,-hr/sh]])
    if projection=='field-least-squares':
        scatter,_,rank,singular=np.linalg.lstsq(coeff,drive,rcond=1e-11)
        if rank<coeff.shape[1] or singular[-1]/singular[0]<1e-10:
            raise ValueError('Modes do not form an independent interface basis.')
    elif projection in ('reciprocal','reciprocal-reverse'):
        # Lorentz reciprocity uses bilinear E-cross-H without complex conjugation.
        def cross(e,h):
            e1,e2=np.split(e,2);h1,h2=np.split(h,2)
            return .5*left[0]['dA']*(h2.T@e1-h1.T@e2)
        if projection=='reciprocal':
            pl,x,pr=cross(el,hl),cross(er,hl),cross(er,hr).T
            a,b,c,d=pl,-x,-x.T,-pr
        else:
            y,pl,pr=cross(el,hr),cross(el,hl).T,cross(er,hr)
            a,b,c,d=y,-pr,-pl,-y.T
        weak=np.block([[a,b],[c,d]])
        if not np.isfinite(np.linalg.cond(weak)) or np.linalg.cond(weak)>1e10:
            raise ValueError('Tangential reciprocal test matrices lack a resolved independent basis.')
        scatter=np.linalg.solve(weak,np.block([[-a,-b],[c,d]]))
    else:raise ValueError('Choose a registered tangential interface projection.')
    mismatch=np.linalg.norm(coeff@scatter-drive,axis=0)/np.linalg.norm(drive,axis=0)
    return scatter,mismatch


def vector_network(bases,lengths,*,projection='reciprocal'):
    """Compose physical propagation and junctions, retaining the signed native propagation constants."""
    if not bases or len(bases)!=len(lengths) or any((not np.isfinite(x) or x<0) for x in lengths):
        raise ValueError('Supply a physical length for every section.')
    count=len(bases[0])
    if count<1 or any(len(m)!=count for m in bases):raise ValueError('Use the same retained basis size at both sides.')
    matcher=Matching(count);residuals=[];nodes=[]
    for i,(modes,length) in enumerate(zip(bases,lengths)):
        if i:
            junction,residual=_interface(bases[i-1],modes,projection)
            nodes.append(junction);residuals.append(residual)
        beta=np.array([m['beta'] for m in modes])
        if np.max(-beta.imag*length)>1e-5:
            raise ValueError('This section would amplify a passive mode. Refine the mesh or absorber before propagation.')
        nodes.append(propagation(beta,length))
    through=propagation(np.ones(count),0.)
    prefix=[through]
    for node in nodes:prefix.append(matcher.cascade(prefix[-1],node))
    suffix=[None]*(len(nodes)+1);suffix[-1]=through
    for i in reversed(range(len(nodes))):suffix[i]=matcher.cascade(nodes[i],suffix[i+1])
    left_drive=np.column_stack((matcher.eye,np.zeros_like(matcher.eye)))
    right_drive=np.column_stack((np.zeros_like(matcher.eye),matcher.eye))
    forward=[];backward=[]
    for i in range(0,len(nodes),2):
        f,_=matcher.junction_waves(prefix[i],suffix[i],left_drive,right_drive)
        _,b=matcher.junction_waves(prefix[i+1],suffix[i+1],left_drive,right_drive)
        forward.append(f);backward.append(b)
    return dict(S=prefix[-1],interface_residuals=np.array(residuals).reshape(-1,2*count),
                forward_left=np.asarray(forward),backward_right=np.asarray(backward),cascade_condition=matcher.condition)


def section_field(modes,amplitudes,backward,offset_um,length_um):
    beta=np.array([m['beta'] for m in modes])
    f=amplitudes*np.exp(1j*beta*offset_um)
    b=backward*np.exp(1j*beta*(length_um-offset_um))
    # The longitudinal component changes the opposite way under reflection.
    e=np.stack([m['E'] for m in modes]);h=np.stack([m['H'] for m in modes])
    E=np.einsum('m,mayz->ayz',f,e)+np.einsum('m,a,mayz->ayz',b,[-1,1,1],e)
    H=np.einsum('m,mayz->ayz',f,h)+np.einsum('m,a,mayz->ayz',b,[1,-1,-1],h)
    return E,H


def port_power(modes,weights):
    """Forward signed axial flux of a coherent modal mixture, including all cross terms."""
    e=np.einsum('m,mayz->ayz',weights,np.stack([m['E'] for m in modes]))
    h=np.einsum('m,mayz->ayz',weights,np.stack([m['H'] for m in modes]))
    return float(.5*modes[0]['dA']*np.sum((e[1]*h[2].conj()-e[2]*h[1].conj()).real))


def port_powers_for_drive(bases,S,drive):
    k=len(bases[0])
    left=port_power(bases[0],S[:k,drive]);right=port_power(bases[-1],S[k:,drive])
    reflection,transmission=(left,right) if drive<k else (right,left)
    return dict(reflection=reflection,transmission=transmission,unaccounted=1-reflection-transmission)


def port_powers(bases,S):
    return [port_powers_for_drive(bases,S,drive) for drive in range(len(S))]
