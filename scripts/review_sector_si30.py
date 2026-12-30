"""Compare angular orders with archived Cartesian full-channel estimates."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import review_ring_decay as old, sector_si30 as m


def read(root,r,j,case='base'):
    rec = root/f'{r}-{j}-{case}'
    path = rec/'samples.npy'
    d = json.loads((rec/'done.json').read_bytes())
    a = np.load(path,allow_pickle=False)
    step = (8*(240 if case=='cut' else 160)+1602)*(2*r if case in ('axis','dt') else r//4)
    if (a.shape!=(1603,11) or not np.isfinite(a).all() or min(a[:,4])<=0 or
        d['cpu'] not in ([1],[2]) or any(d[k]!=v for k,v in dict(samples=m.sha(path),mesh=r,
        run=m.sha(m.__file__),sector=m.sha(m.PLAN),order=j,case=case,library=m.src.m.LIBRARY,
        integrated=True,step=step,test=m.sha(root/'pilot/ok.json')).items())):
        raise ValueError(rec)
    np.testing.assert_array_equal(a[:,0],np.arange(1603)/8)
    return a,d


def full_triplet(path):
    d = json.loads(m.PLAN.read_bytes())
    if (m.sha(path)!=d['detail'] or m.sha(m.PLAN.with_name('triplet-si30.json.gz'))!=d['baseline']
            or m.sha(old.__file__)!=d['estimator']):
        raise ValueError('Different pilot or Cartesian reference')
    stages = json.loads(gzip.decompress(path.read_bytes()))
    return [np.array([stages[i][k]['lines'] if stages[i][k]['valid'] else np.full((3,2),np.nan)
                      for k in (0,1,8,9,16,17)]) for i in (4,6)]


def screen(root,ref):
    med = {}
    hashes = {}
    for j in range(10,17):
        a,d = read(root,24,j)
        hashes[j] = d['samples']
        estimates = old.reduce(a)[1]
        f = np.median(estimates[:,:,0])
        med[j] = round(float(f),9) if np.isfinite(f) else None
    choices = [j for j in (11,13,15) if all(med[q] is not None and
               abs(med[q]-np.median(ref[:,i,0]))<=.01 for i,q in enumerate(range(j-1,j+2)))]
    return dict(sector=m.sha(m.PLAN),worker=m.sha(m.__file__),samples=hashes,
                frequencies=med,eligible=choices,primary=choices[0] if len(choices)==1 else 13)


def diagnostics(a):
    rec,v = old.reduce(a)
    t,u = a[:,0],a[:,4]
    errors = []
    closure = []
    for w,start in enumerate(old.TIMES):
        fit = (t>=start)&(t<=start+100)
        hold = ((t>start+100)&(t<=start+120)) if w<2 else ((t>=40)&(t<60))
        late = (t>160)&(t<=200)
        loss = u[fit][0]-u[fit][-1]
        out = np.trapezoid(a[fit,5:8].sum(axis=1),t[fit])
        closure.append(abs(out/loss-1) if loss>0 else None)
        for q in range(3):
            y = a[:,1+q]
            for f,g in v[3*w+q]:
                if not np.isfinite(f+g):
                    errors.append(None)
                    continue
                z = 2j*np.pi*f-g/2
                root = np.exp(z/8)
                x = y[fit]
                r = x[2:]-2*root.real*x[1:-1]+abs(root)**2*x[:-2]
                mat = np.exp(z*(t-start))
                mat = np.c_[mat.real,mat.imag]
                delta = mat@np.linalg.lstsq(mat[fit],x,rcond=None)[0]-y
                errors.append([np.linalg.norm(r)/np.linalg.norm(x[2:])]+[
                    np.linalg.norm(delta[k])/np.linalg.norm(y[k]) for k in (fit,hold,late)])
    rec.update(closure=closure,errors=errors)
    return rec,v.reshape(-1,2)


def matches(x,y):
    with np.errstate(invalid='ignore',divide='ignore'):
        ok = (x>0)&(y>0)&(abs(x/y-1)<=[.01,.1])
    return ok.reshape(-1,2).sum(axis=0).tolist()


def digest_row(rec,v):
    def limits(x):
        return [float(f'{y:.7g}') for y in (min(x),max(x))] if np.all(np.isfinite(x)) else []
    complete = all(x is not None for x in rec['errors'])
    e = np.max(rec['errors'],axis=0) if complete else []
    c = rec['closure']
    return dict(f=limits(v[:,0]),k=limits(v[:,1]),u=limits(rec['log_energy']),
        local=rec['passed'], energy=int(sum(x is not None and x<=.1 for x in c)),
        err=[float(f'{x:.4g}') for x in e],fit=bool(complete and max(e)<=.05))


def main(args):
    old24,old32 = full_triplet(args.history)
    first = screen(args.root,old24)
    if not args.score:
        m.write(args.output,first)
        print(first)
        return
    if json.dumps(first,sort_keys=True)!=json.dumps(json.loads(args.score.read_bytes()),sort_keys=True):
        raise ValueError("Screen or raw pilot changed")
    j = first["primary"]
    details, compact, values = {},{},{}
    cases = [(r,k,'base') for r in (24,32,48)
             for k in (range(10,17) if r==24 else range(j-1,j+2))]
    for r,k,case in cases+[(24,j,c) for c in m.CASES[1:]]:
        a,d = read(args.root,r,k,case)
        name = f'{r}-{k}-{case}'
        rec,v = diagnostics(a)
        details[name] = dict(data=d,record=rec)
        compact[name] = digest_row(rec,v)
        values[r,k,case] = v
    mesh,baseline,controls = {},{},{}
    for i,k in enumerate(range(j-1,j+2)):
        a,b,c = [values[r,k,'base'] for r in (24,32,48)]
        mesh[k] = [matches(a,b),matches(b,c)]
        baseline[k] = matches(old32[:,i,None,:],b)
    for case in m.CASES[1:]:
        controls[case] = matches(values[24,j,'dt' if case=='axis' else 'base'],values[24,j,case])
    def save(path,v):
        with path.open("xb") as f:
            f.write(gzip.compress(json.dumps(v,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    detail = args.output.with_suffix('.detail.gz')
    save(detail,details)
    save(args.output,dict(code=m.sha(__file__),screen=m.sha(args.score),data=m.sha(detail),
                          stages=compact,pairs=mesh,cartesian=baseline,controls=controls))
    print(mesh,baseline,controls)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('history',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--score',type=Path)
    main(p.parse_args())
