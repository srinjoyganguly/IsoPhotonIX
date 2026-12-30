"""Superpose radial harmonics and score the registered passive triplets."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import review_sector_si30 as r, triplet_si30 as triple

m = r.m
PLAN = m.PLAN.with_name("mixture-si30-protocol.json")
WEIGHTS = np.array([[1,1,1],[-1,1,-1],[1,0,-1]])


def evaluate(t,y,u,p,energy):
    a = np.c_[t,y@WEIGHTS.T,u]
    rec,_,details = triple.stage(a)
    values = np.array([q['lines'] if q['valid'] else np.full((3,2),np.nan)
                       for q in details]).reshape(3,4,2,3,2)
    full = values[:,0]
    events = np.flatnonzero((full[...,1]<0)&(energy[:,None,:]>0)).tolist()
    peak = np.max(abs(values/p-1),axis=(0,1,2,3))
    summary = [float(f'{x:.6g}') if np.isfinite(x) else None for x in peak]
    return dict(fail=rec['fail'],unresolved=24-rec['available'],growth=events,
                relative=summary,early=rec['early'],adjacent=rec['adjacent'],
                matches=r.matches(values,p),full=r.matches(full,p)),[rec,details]


def stage(rows):
    t = rows[0][0][:,0]
    w = (t>=20)&(t<=120)
    fields,ideal,energy,truth = [],[],[],[]
    for x,rec in rows:
        np.testing.assert_array_equal(t,x[:,0])
        y = x[:,2]
        fields.append(y)
        f = rec['fields'][1][1][0]
        energy.append(rec['log_energy'])
        pole = [f,energy[-1][0]]
        a = triple.p.basis(t-20,np.array([pole]))
        ideal.append(a@np.linalg.lstsq(a[w],y[w],rcond=None)[0])
        truth.append(pole)
    u = sum(x[:,4] for x,_ in rows)
    result,raw = {},{}
    for key,signals in [('native',fields),('pure',ideal)]:
        result[key],raw[key] = evaluate(t,np.array(signals).T,u,np.array(truth),np.array(energy).T)
    return result,dict(inputs=truth,energy=energy,**raw)


def score(root,detail):
    plan = json.loads(PLAN.read_bytes())
    old = PLAN.with_name('faces-si30.json.gz')
    d = json.loads(gzip.decompress(old.read_bytes()))
    if (m.sha(PLAN)!='d6c1f597ae54f5a81f29ffa8c9ed2c222dcaf074ff7944e08eea95bcb626f700' or
        m.sha(old)!=plan['parent'] or m.sha(triple.__file__) not in plan['source']):
        raise ValueError('Inputs changed')
    records = json.loads(gzip.decompress(detail.read_bytes()))
    if m.sha(detail)!=d['detail']:
        # Replayed timings may change. Every source array must still match.
        from hashlib import sha256
        s = ''.join(records[k]['data']['samples'] for k in sorted(records))
        if sha256(s.encode()).hexdigest()!='fb9f0c20bd28eb6c10ee43b576bd1988793e36f7b4f403205cab9f29bcbe7f47':
            raise ValueError('Different replay')
    summary,full = {},{}
    for mesh in (24,32,48):
        for case in ('base','cut'):
            rows = []
            for j in (12,13,14):
                x,meta = r.read(root,mesh,j,case)
                data = records[f'{mesh}-{j}-{case}']
                if meta['samples']!=data['data']['samples']:
                    raise ValueError('Changed acquisition')
                independent = json.loads(json.dumps(r.old.reduce(x)[0]))
                if independent['fields']!=data['record']['fields'] or independent['log_energy']!=data['record']['log_energy']:
                    raise ArithmeticError('Single-sector reference disagrees')
                rows.append((x,independent))
            key = f'{mesh}-{case}'
            summary[key],full[key] = stage(rows)
            print(key,summary[key],flush=True)
    return summary,full


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','detail','out','raw'):
        p.add_argument(key,type=Path)
    a = p.parse_args()
    summary,full = score(a.root,a.detail)
    def save(path,x):
        with path.open('xb') as stream:
            stream.write(gzip.compress(json.dumps(x,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    save(a.raw,full)
    save(a.out,dict(code=m.sha(__file__),plan=m.sha(PLAN),detail=m.sha(a.raw),cases=summary))
