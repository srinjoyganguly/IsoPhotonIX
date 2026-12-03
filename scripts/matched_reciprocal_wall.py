"""Fit passive reciprocal edge links to exact static interface jump conditions at a fixed material slice."""
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix, diags, eye, vstack

from scripts.reciprocal_ring_wall import OFFSETS


def constrained_links(fx,fy,nx_at_x,ny_at_x,nx_at_y,ny_at_y,xx,yy,old,eps_si,eps_air,
                      slab=1.,below=0.,eps_sub=1.,curved_x=None,curved_y=None):
    """Retain original diagonals and bounded links outside the physically selected curved wall."""
    shape=fx.shape
    n=fx.size
    if any(q.shape!=shape for q in (fy,nx_at_x,ny_at_x,nx_at_y,ny_at_y,xx,yy)):
        raise ValueError("All material coefficients must share the lateral grid.")
    if old.shape!=(4,*shape):raise ValueError("A reciprocal four-link baseline is required.")
    lower,upper=1/max(eps_si,eps_sub,eps_air),1/min(eps_si,eps_sub,eps_air)
    limits=[]
    for sx,sy in OFFSETS:
        other=np.roll(yy,(-sx,-sy),(0,1))
        lo=np.sqrt(np.maximum(0,xx-lower)*np.maximum(0,other-lower))
        hi=np.sqrt(np.maximum(0,upper-xx)*np.maximum(0,upper-other))
        limits.append(np.minimum(lo,hi)/4)
    limits=np.asarray(limits)
    if curved_x is None:curved_x=(fx>1e-10)&(fx<1-1e-10)
    if curved_y is None:curved_y=(fy>1e-10)&(fy<1-1e-10)
    indices=np.arange(n).reshape(shape)
    pairs=[]
    for k,(sx,sy) in enumerate(OFFSETS):
        # Each pair is stored on the Ex grid, and its second endpoint is an Ey edge.
        used=(limits[k]>1e-12)&(curved_x|np.roll(curved_y,(-sx,-sy),(0,1)))
        if sx:used[-sx:]=False
        if sy:used[:,:-sy]=False
        a=indices[used];b=np.roll(indices,(-sx,-sy),(0,1))[used]
        pairs.extend((k,int(i),int(j),float(c)) for i,j,c in zip(a,b,limits[k][used],strict=True))
    if not pairs:return old.copy(),dict(unknowns=0,success=True)
    other=below*eps_sub+(1-below-slab)*eps_air
    e_t_x=slab*(fx*eps_si+(1-fx)*eps_air)+other
    e_t_y=slab*(fy*eps_si+(1-fy)*eps_air)+other
    h_x=1/(slab/(fx/eps_si+(1-fx)/eps_air)+other)
    h_y=1/(slab/(fy/eps_si+(1-fy)/eps_air)+other)
    xnx,xny,ynx,yny=(v.ravel() for v in (nx_at_x,ny_at_x,nx_at_y,ny_at_y))
    ex,ey=e_t_x.ravel(),e_t_y.ravel()
    # Two exact local probes at each row: normal D is continuous, tangential E is continuous.
    target=np.r_[xnx*(h_x.ravel()-xx.ravel()),xny*(xx.ravel()*ex-1),
                 yny*(h_y.ravel()-yy.ravel()),ynx*(1-yy.ravel()*ey)]
    edge,ix,iy,cap=map(np.asarray,zip(*pairs,strict=True));edge=edge.astype(int);ix=ix.astype(int);iy=iy.astype(int)
    cols=np.arange(len(ix))
    rows=np.r_[ix,n+ix,2*n+iy,3*n+iy]
    values=np.r_[cap*xny[ix],cap*xnx[ix]*ey[iy],cap*ynx[iy],-cap*yny[iy]*ex[ix]]
    system=coo_matrix((values,(rows,np.tile(cols,4))),shape=(4*n,len(cols))).tocsr()
    active=np.unique(rows)
    # Outside the selected region the baseline links remain fixed. Move their contribution to the RHS.
    free=np.zeros_like(old,dtype=bool)
    free.reshape(4,n)[edge,ix]=True
    for k,(sx,sy) in enumerate(OFFSETS):
        fixed=np.where(free[k],0,old[k])
        c=fixed.ravel()
        tgt_y=np.roll(fixed,(sx,sy),(0,1)).ravel()
        target[:n]-=xny*c
        target[n:2*n]-=xnx*c*np.roll(e_t_y,(-sx,-sy),(0,1)).ravel()
        target[2*n:3*n]-=ynx*tgt_y
        target[3*n:]+=yny*tgt_y*np.roll(e_t_x,(sx,sy),(0,1)).ravel()
    baseline=np.clip(old.reshape(4,n)[edge,ix]/cap,-1,1)
    matrix=vstack((system[active],1e-5*eye(len(cols),format="csr")),format="csr")
    rhs=np.r_[target[active],1e-5*baseline]
    # Scaling each column to unit norm preserves the convex problem and avoids slow
    # inner sparse solves for links with very small positive dielectric margins.
    scale=np.sqrt(np.asarray(matrix.power(2).sum(axis=0)).ravel())
    scaled=(matrix@diags(1/scale)).tocsr()
    def objective(point):
        residual=scaled@point-rhs
        return .5*float(residual@residual),np.asarray(scaled.T@residual)
    result=minimize(objective,baseline*scale,method="L-BFGS-B",jac=True,
        bounds=list(zip(-scale,scale,strict=True)),options={"gtol":1e-10,"ftol":1e-15,"maxiter":30000,"maxcor":20})
    point=result.x;grad=objective(point)[1]
    projected=point-np.clip(point-grad,-scale,scale)
    residual=float(np.max(abs(projected)))
    if residual>2e-6 or not result.success:
        # A large irreducible residual can trigger relative-cost termination while
        # a few links are still above stationarity. Center the exact same quadratic
        # at its provisional minimum to avoid cancellation in the small cost change.
        start=point.copy();g0=grad.copy()
        def correction(step):
            delta=scaled@step
            return .5*float(delta@delta)+float(g0@step),g0+scaled.T@delta
        polished=minimize(correction,np.zeros_like(start),method="L-BFGS-B",jac=True,
            bounds=list(zip(-scale-start,scale-start,strict=True)),options={"gtol":1e-10,"ftol":1e-15,"maxiter":30000,"maxcor":20})
        result=polished;point=start+polished.x;grad=objective(point)[1]
        residual=float(np.max(abs(point-np.clip(point-grad,-scale,scale))))
    projected_steps=0
    if residual>2e-6 or not result.success:
        # Bounded projected iterations directly certify stationarity of the original
        # normal equations, independent of a quasi-Newton relative-cost stop.
        hess=(scaled.T@scaled).tocsr();linear=np.asarray(scaled.T@rhs)
        lip=float(np.asarray(abs(hess).sum(axis=1)).max())
        auxiliary=point.copy();acc=1.
        for ii in range(50000):
            after=np.clip(auxiliary-(hess@auxiliary-linear)/lip,-scale,scale)
            next_acc=(1+np.sqrt(1+4*acc**2))/2
            auxiliary=after+(acc-1)/next_acc*(after-point);point=after;acc=next_acc
            if ii%25==0:
                grad=objective(point)[1]
                residual=float(np.max(abs(point-np.clip(point-grad,-scale,scale))))
                if residual<=1e-7:break
        projected_steps=ii+1
        grad=objective(point)[1]
        residual=float(np.max(abs(point-np.clip(point-grad,-scale,scale))))
    if not np.isfinite(point).all() or residual>2e-6:
        raise ValueError(f"Bounded constitutive fit failed stationarity: {result.message}, {residual}")
    normalized=np.clip(point/scale,-1.,1.)
    new=old.astype(float,copy=True);new.reshape(4,n)[edge,ix]=cap*normalized
    return new,dict(unknowns=len(cols),success=True,iterations=int(result.nit),
        fixed_objective_RMS=float(np.sqrt(np.mean((matrix@baseline-rhs)**2))),
        final_objective_RMS=float(np.sqrt(np.mean((matrix@normalized-rhs)**2))),
        largest_bounds_excess=float(max(0.,np.max(abs(normalized))-1)),scaled_projected_gradient=residual,projected_iterations=projected_steps,minimizer="column-scaled bounded quadratic")
