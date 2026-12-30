"""Intervene on sampled azimuthal components of the isolated ring."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts import score_angular_si30 as a, triplet_si30 as t

w,r = a.w,a.r
PLAN = w.PLAN.with_name('alias-si30-protocol.json')
MAP = np.array([[1,-1,1],[1,1,0],[1,-1,-1]])
SLOTS = [0,1,8,9,16,17]


def bands(xy,n):
    v = (xy*w.RADIAL).sum(-1)[:,:,::128//n]
    c = np.fft.rfft(v,axis=-1).real/n
    c[:,:,1:-1] *= 2
    j = np.arange(n//2+1)
    all3 = np.stack([c[:,1,g].sum(-1) for g in (j%4==0,j%2==1,j%4==2)],axis=1)
    return c[:,:,12:15],all3,c[:,1,8:11]+c[:,1,16:19]


def trial(d,truth):
    info,_,raw = t.stage(d)
    v = np.full((6,3,2),np.nan)
    x = d[:,0]
    y = d[:,1:4]
    test = (x>160)&(x<=200)
    for j,i in enumerate(SLOTS):
        rec = raw[i]
        if rec['valid']:
            v[j] = rec['lines']
            z = x-r.old.TIMES[j//2]
            fit = (z>=0)&(z<=100)
            b = t.basis(z,v[j])
            err = b@np.linalg.lstsq(b[fit],y[fit],rcond=None)[0]-y
            rec['late'] = (np.linalg.norm(err[test],axis=0)/np.linalg.norm(y[test],axis=0)).tolist()
    ok = bool(np.all(v>0,where=np.arange(18).reshape(6,3,1)!=14))
    k = v[4,2,1]
    late = all(max(raw[i].get('late',[1]))<=.05 for i in SLOTS)
    growth = bool(k<0)
    return [ok and bool(np.isfinite(k) and k!=0),growth,late,*r.matches(v,truth),
            round(k,11) if np.isfinite(k) else None,info['early'],info['adjacent'],info['fail']], [info,raw]


def scan(q,xy,n,old):
    p,groups,side = bands(xy,n)
    d = q[:,:8].copy()
    d[:,5:8] = q[:,5:11].reshape(-1,3,2).sum(2)
    poles,analysis = [],[]
    for y in p.transpose(2,0,1):
        d[:,1:4] = y
        rec,v = r.diagnostics(d)
        analysis.append(rec)
        poles.append(v.reshape(3,3,2,2)[:,1].reshape(6,2))
    truth = np.stack(poles,axis=1)
    if np.linalg.norm(groups@MAP-q[:,1:4])>1e-12*np.linalg.norm(q[:,1:4]):
        raise ValueError('Probe mismatch')
    base = p[:,1,:]
    trials = [base+((mask>>np.arange(3))&1)*(groups-base) for mask in range(8)]
    rows,full = [],[]
    for values in trials+[base+side,groups-side]:
        d[:,1:4] = values@MAP
        score,raw = trial(d,truth)
        rows.append(score)
        full.append(raw)
    for j,i in enumerate(SLOTS):
        if not np.array_equal(np.sign(full[7][1][i]['lines']),np.sign(old[j])):
            raise ValueError('Sign mismatch')
    return rows,[analysis,full]


def replay(root,detail,base,history,out):
    plan = json.loads(PLAN.read_bytes())
    arc = PLAN.with_name('angular-si30.json.gz')
    if (w.sha(PLAN)!='9269c693f01635720b38ce7caa6b5ad11c8a5efeb4d1455dc8ec91718157aed3'
        or w.sha(t.__file__)!=plan['triplet'] or w.sha(arc)!=plan['angular']
        or w.sha(detail)!=json.loads(gzip.decompress(arc.read_bytes()))['detail']):
        raise ValueError('Unregistered input')
    rows,errors,raw = [],[],[]
    data = json.loads(gzip.decompress(detail.read_bytes()))
    for h,prev,old in zip((24,32),data,r.full_triplet(history),strict=True):
        trace = root/str(h)/'trace.npy'
        if w.sha(trace)!=prev['run']['samples']:
            raise ValueError('Changed fields')
        q = np.load(trace)
        xy = w.confirm(q,w.reference(base,h))
        small,full = [bands(xy,n)[0] for n in (64,128)]
        errors.append((np.linalg.norm(small-full,axis=0)/np.linalg.norm(full,axis=0)).tolist())
        for n in (64,128):
            s,f = scan(q,xy,n,old)
            rows.append(s)
            raw.append(f)
            print(h,n,s,flush=True)
    path = out.with_suffix('.detail.gz')
    a.a.save(path,raw)
    bits = [bit for bit in (1,2,4) if all(test[1]==bool(bit&i)
            for group in rows[2:] for i,test in enumerate(group[:8]))]
    legal = len(bits)==1 and np.max(errors)<=.01 and all(
        test[0] and (j>=2 or not test[1]) for j,group in enumerate(rows) for test in group)
    near = all(group[8][1] and not group[9][1] for group in rows[2:])
    a.a.save(out,dict(plan=w.sha(PLAN),code=w.sha(__file__),raw=w.sha(path),errors=errors,rows=rows,
                      sign=bits,attributed=bool(legal),nearest=bool(legal and near)))


if __name__=='__main__':
    replay(*map(Path,sys.argv[1:]))
