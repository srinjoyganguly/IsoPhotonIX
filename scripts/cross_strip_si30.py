"""Follow the independently registered index and extinction exchange."""
import json
import gzip
from pathlib import Path
import sys

import numpy as np

from scripts import strip_si30 as s
from scripts import score_strip_si30 as test


def crossed(ref,home):
    plan=s.RULE.with_name('strip-si30-cross.json')
    if s.sha(plan)!='38cdb2b860a3521b39be528da2bc076f351c3c7e1ee330fc8f6196eb3fec1445':
        raise ValueError('Changed protocol')
    pins=json.loads(plan.read_bytes())
    base=plan.with_name('strip-si30.json.gz')
    if s.sha(base)!=pins['base'] or s.sha(test.__file__)!=pins['review']:
        raise ValueError('Changed control')
    original=test.read_cases(ref)
    if [v[-1] for v in original.values()]!=json.loads(gzip.decompress(base.read_bytes()))['checkpoints']:
        raise ValueError('Different native inputs')
    out={}
    home.mkdir(exist_ok=True)
    inputs={(n,k):ks for n,k,_,ks in s.inputs()}
    stamps=[]
    for n in (810,830):
        for q in s.SECTORS:
            a={}
            for m,k in (('S','J'),('J','S')):
                for g in range(4):
                    val=original[n,q,m,g]
                    a[m,m,g]=val
                    spec=[n,q,m+k,g,val[0],inputs[n,k]]
                    path=home/f'{n}-{q}-{m}{k}-{g}.gz'
                    sample=path.with_suffix('.npy')
                    if not path.exists():
                        rows,eh=s.quartet(*spec)
                        with sample.open('xb') as f:
                            np.save(f,eh,allow_pickle=False)
                        s.save(path,dict(arm=spec,rows=rows,source=s.sha(__file__),fields=s.sha(sample)))
                    obj=json.loads(gzip.decompress(path.read_bytes()))
                    if (obj['arm']!=spec or obj['source']!=s.sha(__file__) or obj['fields']!=s.sha(sample)
                        or obj['rows'][0]!=val[1][0] or [x['k'] for x in obj['rows']]!=inputs[n,k]):
                        raise ValueError('Changed control or mismatched k=0')
                    a[m,k,g]=val[0],obj['rows'],np.load(sample,allow_pickle=False),s.sha(path)
                    stamps.append(s.sha(path))
            def power(m,k,g):
                return np.exp(-10*test.rate(a[m,k,g][1]))
            rows=[test.study({(k,g):a[m,k,g] for k in 'SJ' for g in range(4)}) for m in 'SJ']
            largest=max(float(np.max(abs(power('S',k,g)-power('J',k,g)))) for k in 'SJ' for g in range(4))
            overlap=min(s.balanced(u,v) for k in 'SJ' for g in range(4)
                        for u,v in zip(a['S',k,g][2],a['J',k,g][2],strict=True))
            valid=all(row['eligible'] for row in rows) and overlap>=.95
            out[f'{n}-{q}']=dict(fixed_n=rows,max_fixed_k=largest,min_overlap=overlap,eligible=valid,
                passed=bool(largest<=.002 and all(all(row['pass_over_two_points']) for row in rows)) if valid else None)
    return dict(plan=s.sha(plan),worker=s.sha(__file__),checkpoints=stamps,results=out)


if __name__=='__main__':
    result=crossed(*map(Path,sys.argv[1:3]))
    s.save(Path(sys.argv[3]),result)
    for tag,v in result['results'].items():
        print(tag,v['passed'],v['max_fixed_k'])
