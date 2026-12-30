"""Check frozen stack decisions with independent characteristic matrices."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from hashlib import sha256

import numpy as np

from scripts import shape_si30 as s

PIN = '3d456cf6ac47ee577544eb4a951f76be8fc18e08a9b09c03529ac96d8acca61f'
FRESH = (1450390625+781250*np.arange(256))/1e9
m = s.m


def read(folder):
    receipt = s.PLAN.with_name('shape-si30-design.json.gz')
    data = json.loads(gzip.decompress(receipt.read_bytes()))
    if (m.sha(receipt)!=PIN or data['protocol']!=m.sha(s.PLAN) or
            data['script']!=m.sha(s.__file__) or data['parent']!=m.sha(s.earlier.__file__)):
        raise ValueError('Changed selection')
    trials = [json.loads((folder/f'{i}.json').read_bytes())['outcome'] for i in range(65)]
    if sha256(json.dumps(trials,separators=(',',':')).encode()).hexdigest()!=data['digest']:
        raise ValueError('Changed outcomes')
    for label,index in data['selected'].items():
        if index is not None and (trials[index]!=data['best'][str(index)] or not trials[index]['eligible']):
            raise ValueError('Ineligible selection')
    return data,trials


def audit(x,w):
    stress = s.noise(len(x)//2)
    errors = []
    for deg,pol in s.CHANNELS:
        def boundary(v):
            n,d = s.split(v)
            return m.matrix(n,d+v[-1]*stress,w,deg,pol)
        r,g = s.response(x,w,stress,deg,pol)
        R,T = boundary(x)
        def check(h):
            diff = [(boundary(x+e)[0]-boundary(x-e)[0])/(2*h) for e in np.eye(len(x))*h]
            return np.max(abs(g-np.stack(diff,-1)),axis=(0,1))
        errors.append([np.max(abs(r-R)),np.max(abs(R+T-1)),*check(1e-5),*check(2.5e-6)])
    return np.max(errors,axis=0)


def process(n,d,noise):
    outcomes = []
    maximum = 0.
    for section in np.array_split(noise+d,32):
        tests = [((section>=.06)&(section<=.32)).all(1),section.sum(1)<=m.CAP]
        for t,p in [*s.CHANNELS,(22.5,False),(22.5,True)]:
            R,T = m.matrix(n,section,FRESH,t,p)
            maximum = max(maximum,float(np.max(abs(R+T-1))))
            if not np.isfinite(R+T).all():
                raise ArithmeticError('Non-finite power')
            tests.append(R.max(1)<=.02)
        outcomes.append(np.stack(tests,axis=1))
    return np.vstack(outcomes),maximum


def assess(x,draws,baseline):
    w = np.array(m.inputs()[1])
    n,d = s.split(x)
    a = len(d)
    means = np.stack([m.means(n,d,ws) for ws in (w,FRESH)])
    errors = audit(x,w)
    valid = np.all(errors<=[1e-11,1e-11,*[2e-6]*len(x),*[2e-7]*len(x)])
    laws = []
    successes = []
    local = draws[:,1:a+1]
    for i,z in enumerate([.003*draws[:,:1]+.002*local,m.NOISE*local]):
        tests,maximum = process(n,d,z)
        valid &= maximum<=1e-11
        success = tests.all(1)
        successes.append(success)
        joint = int(success.sum())
        prior = baseline[i] if baseline else success
        laws.append(dict(energy=maximum,mask_sha256=sha256(np.packbits(tests).tobytes()).hexdigest(),
                         counts=tests.sum(0).tolist(),joint=joint,lower=s.earlier.c.old.s.lower(joint),
                         gain=int((success&~prior).sum()),loss=int((prior&~success).sum())))
    passed = valid and np.all(means<=m.LIMITS) and min(law['lower'] for law in laws)>=.98
    return dict(means=means.tolist(),errors=errors.tolist(),valid=bool(valid),
                laws=laws,passed=bool(passed)),successes


def verify(folder):
    result,trials = read(folder)
    draws = np.random.Generator(np.random.PCG64(84238)).standard_normal((8192,5))
    prior = np.r_[s.earlier.read()['solution']['x'][:6],2.5]
    control,base = assess(prior,draws,None)
    rows = {}
    for label,i in result['selected'].items():
        group = [t for t in trials if len(t['x'])==2*int(label)+1]
        row = dict(trials=len(group),status=dict(Counter(t['status'] for t in group)),
                   eligible=sum(t['eligible'] for t in group),best_residual=max(t['residual'] for t in group),
                   selection=i)
        if i is not None:
            row.update(assess(np.asarray(trials[i]['x']),draws,base)[0])
        rows[label] = row
    ok = any(r['selection']==result['chosen'] and r.get('passed',False) for r in rows.values())
    return dict(design=PIN,script=m.sha(__file__),numpy=np.__version__,passed=ok,
                order='Means train then fresh, 0 and 45 degrees. Errors R, conservation, derivatives n,d,radius '
                      'at 1e-5 then 2.5e-6. Laws shared then independent. Counts for box, cap, normal, '
                      '45 TE, TM, 22.5 TE, TM. Gains and losses vs previous three-layer continuous design.',
                prior=control,rows=rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trials',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    m.save(args.output,verify(args.trials))
