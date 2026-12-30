"""Cross-check Cartesian angular projections against archived centre poles."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts import angular_si30 as w, review_flux_si30 as flux, score_absorber_si30 as a

r = a.ref


def project(xy,n):
    skip = 128//n
    radial = np.sum(xy*w.RADIAL,axis=-1)[:,:,::skip]
    return (2/n)*(radial@np.exp(13j*w.ANGLE[::skip]))


def derivative(q):
    raw = []
    for start in r.old.TIMES:
        z = q[(q[:,0]>=start)&(q[:,0]<=start+100)]
        for y in z[:,1:4].T:
            raw.extend(r.old.fit(z[:-1,0],np.diff(y)))
    return raw,np.array([v[:2] if isinstance(v,list) else [np.nan]*2 for v in raw])


def score(root,base,history,source,prior,wall,archive,out):
    d = w.identity()
    split = root/'pair.npy'
    if (json.loads((root/'pilot.json').read_bytes())!=dict(d,pair=w.sha(split)) or
        w.sha(flux.__file__)!='1bbd6a1c23b0e97cc35b3c47f0b78638b7e5229acc9e5da4555d251de5441453'):
        raise ValueError('Changed pilot or flux controls')
    np.testing.assert_array_equal(*np.load(split))
    old = a.w.old_traces(prior)
    extra = w.PLAN.with_name('angular-si30-supplement.json')
    blob = w.PLAN.with_name('absorber-si30.json.gz')
    if (w.sha(blob)!=json.loads(extra.read_bytes())['receipt'] or
        w.sha(archive)!=json.loads(gzip.decompress(blob.read_bytes()))['detail']):
        raise ValueError('Wrong supplement')
    target = json.loads(gzip.decompress(archive.read_bytes()))
    v,detail,rows = {},[],[]
    complete = True
    for h,cart,expected in zip((24,32),r.full_triplet(history),old[:2],strict=True):
        p = root/str(h)
        data = p/'trace.npy'
        key = dict(d,mesh=h,step=720.5*h,samples=w.sha(data),pilot=w.sha(root/'pilot.json'))
        run = json.loads((p/'done.json').read_bytes())
        b,check = r.read(source,h,13,'cut')
        if (any(run[k]!=x for k,x in key.items()) or run['cpu'] not in ([1],[2])
            or check['samples']!=expected):
            raise ValueError('Acquisition mismatch')
        cyl = r.diagnostics(b)[1]
        alt,rec = r.read(wall/'5',h,13,'cut')
        if rec!=target[15+len(rows)][0]:
            raise ValueError('Wrong onset')
        cart = cart[:,1,None,:]
        data = np.load(data)
        xy = w.confirm(data,w.reference(base,h))
        energy = [flux.integrate(data[:,:13],t) for t in r.old.TIMES]
        q = data[:,:8].copy()
        q[:,5:] = data[:,5:11].reshape(-1,3,2).sum(axis=2)
        row = dict(balance=sum(t['passed'] for t in energy))
        info = dict(run=run,flux=energy)
        small,z = [project(xy,n) for n in (64,128)]
        def norm(x):
            return np.linalg.norm(x,axis=0)
        rho = [norm(x)/norm(z.real) for x in (small.real-z.real,small.imag,z.imag)]
        row['errors'] = np.max(rho,axis=1).tolist()
        info['errors'] = np.array(rho).tolist()
        complete &= max(row['errors'])<=.01 and row['balance']==3
        for n,x in [(64,small),(128,z)]:
            q[:,1:4] = x.real
            info[n],y = r.diagnostics(q)
            v[h,n] = y
            test = row[n] = r.digest_row(info[n],y)
            complete &= test['local'] and test['fit'] and test['energy']==3
        info['diff'],u = derivative(q)
        row.update(pair=r.matches(v[h,64],y),cart=r.matches(y,cart),reverse=r.matches(cart,y),
                   far=r.matches(y,r.diagnostics(alt)[1]),
                   cyl=r.matches(y,cyl),diff=r.matches(u,y),dcart=r.matches(u,cart),dcyl=r.matches(u,cyl))
        complete &= row['pair']==[18,18]
        rows.append(row)
        detail.append(info)
    mesh = [r.matches(v[24,n],v[32,n]) for n in (64,128)]
    complete &= mesh==[[18,18]]*2
    full = out.with_suffix('.detail.gz')
    a.save(full,detail)
    a.save(out,dict(worker=d['angular'],plan=d['plan'],scorer=w.sha(__file__),detail=w.sha(full),
       stages=rows,mesh=mesh,complete=complete,cart=complete and all(x['cart']==[108,108] for x in rows),
       supplement=w.sha(extra),far=complete and all(x['far']==[18,18] for x in rows),
       cyl=complete and all(x['cyl']==[18,18] for x in rows)))


if __name__=='__main__':
    score(*map(Path,sys.argv[1:]))
