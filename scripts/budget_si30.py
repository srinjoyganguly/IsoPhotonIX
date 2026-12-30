"""Partition the signed gap between primary pole and aperture increments."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scripts import review_flux_si30 as f


PLAN = f.m.PLAN.with_name('budget-si30-protocol.json')
ORDER = 'pole minus log-energy, log-energy minus outward, x remainder, y, z'


def partition(a,start,windows):
    v = a[(a[:,0]>=start)&(a[:,0]<=start+100)]
    dt = np.diff(v[:,0])
    if len(dt)!=800 or not np.all(dt>0):
        raise ValueError('Wrong clock')
    weights = (np.r_[dt,0.]+np.r_[0.,dt])/2
    z = weights@v[:,4:]
    direct = [windows['storage_integral'],*windows['face_integrals'],*windows['aperture_integrals']]
    rates = z/z[0]
    if np.max(abs(rates-np.asarray(direct)/direct[0]))>1e-12:
        raise ValueError('Inconsistent quadrature')
    x,y,h,end = rates[1:].reshape(4,2).sum(1)
    log = windows['log_rate']
    return np.array([log,log-x-y-h,x-end,y,h,end])


def terms(delta,increment):
    gap = increment-delta[-1]
    parts = np.broadcast_to(delta[:5],np.shape(increment)+(5,)).copy()
    parts[...,0] = increment-delta[0]
    error = abs(delta[1:5].sum()-delta[0]+delta[5])
    if np.isfinite(gap):
        error = max(error,abs(parts.sum()-gap))
    if error>1e-12 or not np.isfinite(error):
        raise ValueError('Unclosed budget')
    return gap,parts,error


def score(gap,parts,checks):
    same = (gap[...,None]*parts)>0
    dominant = same&(abs(parts-gap[...,None])<=.2*abs(gap[...,None]))
    stable = (parts[1]!=0)&(abs(parts[1]-parts[0])<=.1*abs(parts[1]))
    ok = dominant.all((0,1))&stable.all(0)&checks
    return dict(min_terms=np.nanmin(parts,(0,1)).tolist(),max_terms=np.nanmax(parts,(0,1)).tolist(),
                min_gap=np.nanmin(gap),max_gap=np.nanmax(gap),local=checks,
                available=int(np.isfinite(gap).sum()),required=int(gap.size),
                dominant=dominant.sum((0,1)).tolist(),stable=stable.sum(0).tolist(),
                passed=ok.tolist())


def verify(root,reduction,detail,path):
    p = f.m.sha
    if p(PLAN)!='e109202f85d6b12edc79e2e4ee6dbd9b33264f021b3032de8affa24038a04182' or p(f.m.PLAN)!=json.loads(PLAN.read_bytes())['parent']:
        raise ValueError('Unexpected registration')
    data = json.loads(gzip.decompress(reduction.read_bytes()))
    raw = gzip.decompress(detail.read_bytes())
    if (not data['complete'] or data['offset'] or data['script']!=p(f.__file__) or data['protocol']!=p(f.m.PLAN)
            or sha256(raw).hexdigest()!=data['detail_sha256']):
        raise ValueError('Different reductions')
    checks = True
    detail = json.loads(raw)
    rows = []
    for tag in ('24','32'):
        case = data['meshes'][tag]
        checks &= all(case['windows_passed']) and all(d['passed'] for d in case['stages'])
        out = []
        for j,load in enumerate((False,True)):
            a,key = f.read(root,int(tag),load)
            if key!=case['receipts'][j]:
                raise ValueError('Changed data')
            d = detail[tag]
            windows = []
            for i,start in enumerate(f.p.prior.TIMES):
                v = partition(a,start,d['flux'][j][i])
                poles = np.array([[pair[0][1] if pair is not None else np.nan for pair in group[:2]]
                                  for group in d['fields'][j][i]['poles']])
                windows.append(np.c_[poles.flatten(),np.broadcast_to(v,(8,6))])
            out.append(np.vstack(windows))
        rows.append([terms(t[1:],t[0]) for t in out[1]-out[0]])
    gap,parts,error = [np.array([[r[i] for r in group] for group in rows]) for i in range(3)]
    def nullable(a):
        return np.where(np.isfinite(a),a,None).tolist()
    return dict(plan=p(PLAN),script=p(__file__),reduction=p(reduction),order=ORDER,
                detail=f.p.save(path,dict(gap=nullable(gap),terms=nullable(parts))),
                maximum_imbalance=error.max(),**score(gap,parts,checks))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','reduction','detail','output','rows'):
        parser.add_argument(name,type=Path)
    a = parser.parse_args()
    f.p.save(a.output,verify(a.root,a.reduction,a.detail,a.rows))
