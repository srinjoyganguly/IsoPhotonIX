"""Test contamination of a high fitted pole by another probe combination."""
import json
from pathlib import Path
import sys

import numpy as np

from scripts.alias_si30 import MAP,PLAN,a,r,t,w


def line(x,y,f):
    from scipy.optimize import least_squares
    def model(z):
        b = t.basis(x,z[None])
        return b@np.linalg.lstsq(b,y,rcond=None)[0]
    fit = least_squares(lambda v:(model(v)-y)/np.linalg.norm(y),[f,0],
        xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=200)
    if not fit.success or abs(fit.x[0]-f)>.01:
        raise RuntimeError('Unresolved branch')
    return model(fit.x),fit.x.tolist()


def solve(q,start):
    x,y = q[:,0]-start,q[:,1:4]
    train = (x>=0)&(x<=100)
    hold = ((x>100)&(x<=120)) if start!=60 else ((x>=-20)&(x<0))
    z = np.linalg.solve(MAP.T,y[train].T).T
    b,p = zip(*(line(x[train],row,f) for row,f in zip(z.T,t.START)))
    b = np.array(b).T
    raw = []
    for weights in [*((i>>np.arange(3))&1 for i in range(8)),*[np.array([d,0,0]) for d in (.25,.5,.75)]]:
        field = (b+weights*(z-b))@MAP
        if np.all(weights==1):
            np.testing.assert_allclose(field,y[train],atol=1e-12,rtol=1e-12)
        for v,ok in t.lines(x[train],field):
            if not (ok and len(v)==3 and np.all(abs(v[:,0]-t.START)<=.01)):
                raw.append([v.tolist(),None])
                continue
            m = t.basis(x,v)
            err = m@np.linalg.lstsq(m[train],field,rcond=None)[0]-y
            u = q[:,0]
            errors = [float(max(np.linalg.norm(err[k],axis=0)/np.linalg.norm(y[k],axis=0)))
                      for k in (hold,u<10,(u>=10)&(u<20),(u>160)&(u<=200))]
            raw.append([v.tolist(),errors])
    return p,raw


def test(root,base,history,out):
    spec = PLAN.with_name('probes-si30-protocol.json')
    if (w.sha(spec)!='562ca179316c4c1cf24c953057e6c5f678891d1814b04ce4c2b8afd6432e65b1'
        or w.sha(PLAN)!=json.loads(spec.read_bytes())['parent']
        or w.sha(t.__file__)!=json.loads(PLAN.read_bytes())['triplet']):
        raise ValueError('Input drift')
    records,checks = [],[]
    for h,old in zip((24,32),r.full_triplet(history),strict=True):
        path = root/str(h)
        q = np.load(path/'trace.npy')
        if w.sha(path/'trace.npy')!={
             24:'c03758ee45f603790d006234b03eeafbe71dc4b4d37fca3192407a2f60c019dd',
             32:'a4ae71aee920adcfef481c5a04983667aed06d1718fbd2d3d85047760c8840cd'}[h]:
            raise ValueError('Trace changed')
        w.confirm(q,w.reference(base,h))
        for j,start in enumerate(r.old.TIMES):
            poles,raw = solve(q,start)
            records.append([poles,raw])
            ok = []
            for i,(v,e) in enumerate(raw):
                if e is None:
                    ok.append(False)
                    continue
                sign = np.sign(np.array(v)[:,1])
                if i in (14,15):
                    np.testing.assert_array_equal(sign,np.sign(old[2*j+i-14,:,1]))
                neg = h==32 and j==2 and i<16 and i%4==2
                ok.append(np.array_equal(sign[:2],[1,1]) and
                          (i in (16,18,20) and h==32 and j==2 or sign[2]==(-1 if neg else 1)))
            errors = np.array([e or [1]*4 for _,e in raw])
            checks.append([int(sum(ok)),(errors<=.05).sum(axis=0).tolist()])
    path = out.with_suffix('.detail.gz')
    a.a.save(path,records)
    upper = [raw[i][0][2][1] if raw[i][1] else None for i in (0,16,18,20,2)]
    success = checks==[[22,[22]*4]]*6 and poles[2][1]>0 and all(np.diff(upper)<0)
    a.a.save(out,dict(plan=w.sha(spec),code=w.sha(__file__),raw=w.sha(path),checks=checks,
        single=poles[2][1],upper=upper,passed=success))


if __name__=='__main__':
    test(*map(Path,sys.argv[1:]))
