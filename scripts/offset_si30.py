"""Failure accounting for the two-line ring fits and a separate DC diagnostic."""
import numpy as np

from scripts import poles_si30 as p

PLAN = p.PLAN.with_name("offset-si30-protocol.json")
GROUPS = ((0,1,2),(1,2),(0,2),(0,1))


def solve(t,y,dc):
    norm = np.linalg.norm(y,axis=0)
    if np.any(norm==0) or not np.allclose(np.diff(t),t[1]-t[0],rtol=0,atol=1e-9):
        raise ValueError("Require non-dark channels at a common cadence")
    z = y/norm
    a,b,c = p.pencil(np.diff(z,axis=0) if dc else z,t[1]-t[0])
    if dc:
        from scipy.optimize import least_squares
        def residual(v):
            q = np.c_[p.basis(t,v.reshape(2,2)),np.ones(len(t))]
            return (q@np.linalg.lstsq(q,z,rcond=None)[0]-z).ravel()
        r = least_squares(residual,[.64,0,.67,0],max_nfev=200,xtol=1e-13,gtol=1e-13,ftol=1e-13)
        if not r.success:
            raise ArithmeticError(r.message)
        n = r.x.reshape(2,2)[np.argsort(r.x[::2])]
    else:
        n = p.nonlinear(t,z)
    return a,n,b,c


def window(data,start,dc):
    t = np.round(data[:,0]-start,10)
    train = (t>=0)&(t<=100)
    test = ((t>100)&(t<=120)) if start<60 else ((t>=-20)&(t<0))
    if train.sum()!=801 or test.sum()!=160:
        raise ValueError("Missing samples")
    y = data[:,1:4]
    u = t[train]
    x = u-u.mean()
    energy = -(x@np.log(data[train,4]))/(x@x)
    pairs = [solve(u,y[train][:,i],dc) for i in GROUPS]
    checks = []
    for poles in pairs[0][:2]:
        if poles is None:
            raise ArithmeticError("Full-receiver model is unresolved")
        a = p.basis(t,poles)
        if dc:
            a = np.c_[a,np.ones(len(a))]
        coeff = np.linalg.lstsq(a[train],y[train],rcond=None)[0]
        delta = a@coeff-y
        err = [np.linalg.norm(delta[i],axis=0)/np.linalg.norm(y[i],axis=0) for i in (train,test)]
        c = coeff[0]-1j*coeff[1]
        checks.append(dict(relative=np.array(err).tolist(),
                           parity=[abs(c[1]/c[0]-1),abs(c[2]/c[0])]))
        if dc:
            checks[-1]['offset'] = coeff[-1].tolist()
    return dict(energy=energy,checks=checks,
                poles=[[None if v is None else v.tolist() for v in g] for g in pairs])


def stage(data,dc=False):
    rows = [window(data,s,dc) for s in p.prior.TIMES]
    values = np.array([[[v if v is not None else np.full((2,2),np.nan)
                         for v in q[:2]] for q in row['poles']] for row in rows])
    missing = np.argwhere(~np.isfinite(values[:,:,:,0,0]))
    k = np.array([r["energy"] for r in rows])
    f,g = np.moveaxis(values[:,:,:,0],-1,0)
    err = np.array([[q["relative"] for q in r["checks"]] for r in rows])
    parity = np.array([[q["parity"] for q in r["checks"]] for r in rows])
    bounds = np.stack([np.nanmin(values,(0,1,2)),np.nanmax(values,(0,1,2))])
    more = [q[0] for row in rows for block in row["poles"] for q in block[2:] if q is not None]
    # Missing fits fail completeness. Keep diagnostics on identifiable values
    # separate so a missing value is not reported as a negative rate.
    flags = dict(complete=not len(missing),positive=np.nanmin(g)>0,band=np.nanmax(abs(f-1/1.55))<=.03,
                 train=err[:,:,0].max()<=.05,test=err[:,:,1].max()<=.05,
                 agreement=np.nanmax(abs(g[:,:,0]/g[:,:,1]-1))<=.05,
                 stable=all(np.nanmax(a)-np.nanmin(a)<=r*np.nanmin(a) for a,r in ((f,.002),(g,.05))),
                 energy=min(k)>0 and np.nanmax(abs(g/k[:,None,None]-1))<=.1)
    result = dict(limits=bounds.tolist(),energy=k.tolist(),parity_max=parity.max((0,1)).tolist(),
                  passed=all(flags.values()),fail=[key for key,value in flags.items() if not value],
                  errors=err.max((1,3)).tolist(),higher=len(more),
                  higher_limits=[np.min(more,0).tolist(),np.max(more,0).tolist()] if more else [])
    branch = values[:,:,:,0].reshape(-1,2,2)
    if len(missing):
        result['unavailable_window_group_method'] = missing.tolist()
    return result,branch,rows
