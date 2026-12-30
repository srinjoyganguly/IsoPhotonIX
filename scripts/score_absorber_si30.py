"""Retain signed pole, energy and integrated outward flux estimates."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts import absorber_si30 as w

ref = w.faces.ref
sha = w.m.sha


def losses(a):
    rows = []
    for start in ref.old.TIMES:
        t = a[:,0]
        block = a[(t>=start)&(t<=start+100)]
        u,r,b,h = np.trapezoid(block[:,4:8],block[:,0],axis=0)
        rows.append([r/u,(b+h)/u,(r+b+h)/u])
    return np.array(rows)


def shift(x,y):
    with np.errstate(divide='ignore',invalid='ignore'):
        q = x/y-1
    passed = np.all((x>0)&(y>0)) and (np.all(x>1.1*y) or np.all(x<.9*y))
    return bool(passed),[float(v) if np.isfinite(v) else None for v in (q.min(),q.max())]


def save(path,x):
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(x,separators=(',',':'),allow_nan=False).encode(),mtime=0))


def score(root,prior,history,out):
    old = w.old_traces(prior)
    cart = ref.full_triplet(history)[1][:,1,None,:]
    ident = dict(w.faces.identity(),absorber=sha(w.__file__),pin=w.PIN)
    details,rows,values,rates = [],[],[],[]
    pulses = {}
    local = True
    for i,(r,z,t) in enumerate(w.WALLS):
        where = root/str(i)
        pilot = where/'pilot'
        key = dict(ident,wall=[r,z,t])
        split = pilot/'split.npy'
        if json.loads((pilot/'ok.json').read_bytes())!=dict(key,test=sha(split)):
            raise ValueError('Pilot mismatch')
        np.testing.assert_array_equal(*np.load(split))
        for h,base in zip(w.MESH,old,strict=True):
            a,d = ref.read(where,h,13,'cut')
            c = d['material']
            if (any(d[k]!=v for k,v in key.items()) or (i==0 and d['samples']!=base)
                or c['grid']!=[(r+t)*h,(2*z+1.5)*h] or not 0<=c['error']<=1e-10
                or pulses.setdefault(h,c['pulse'])!=c['pulse']):
                raise ValueError('Acquisition mismatch')
            rec,v = ref.diagnostics(a)
            flux = losses(a)
            e = np.array(rec['log_energy'])
            test = ref.digest_row(rec,v)
            with np.errstate(invalid='ignore',divide='ignore'):
                count = int(sum((e>0)&(abs(flux[:,2]/e-1)<=.1)))
            local &= test['local'] and test['energy']==3 and test['fit'] and count==3
            rows.append(dict(test,flux=np.round(np.median(flux,axis=0),11).tolist(),balance=count))
            details.append([d,rec,flux.tolist()])
            values.append(v)
            rates.append(np.r_[v[:,1],e,flux[:,2]])
    v = np.array(values).reshape(-1,3,18,2)
    mesh = [[ref.matches(x,y),ref.matches(y,z)] for x,y,z in v]
    pairs = {(i,j):[ref.matches(x,y) for x,y in zip(v[i],v[j])] for i,j in
             [(4,6),(5,6),(7,0),(8,5),(9,0),(10,5)]}
    angles = [ref.matches(cart,b) for _,b,_ in v]
    dist = abs(v[:,1,:,1]-np.median(cart[:,:,1]))
    closer = int(sum(dist[5]<dist[0]))
    k = np.array(rates).reshape(-1,3,24)
    moved,limits = shift(k[0],k[5])
    stable = all(a==[18,18] for i in (4,5) for a in pairs[i,6])
    effect = local and moved and stable
    detail = out.with_suffix('.detail.gz')
    save(detail,details)
    save(out,dict(scorer=sha(__file__),worker=ident['absorber'],plan=w.PIN,detail=sha(detail),
                  stages=rows,mesh=mesh,pairs={f'{i}/{j}':a for (i,j),a in pairs.items()},
                  cartesian=angles,closer=closer,limits=limits,local=local,effect=effect,
                  explain=effect and closer==18 and angles[5]==[108,108]))


if __name__=='__main__':
    score(*map(Path,sys.argv[1:]))
