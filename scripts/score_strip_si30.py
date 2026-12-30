"""Compare matched power-normalized strip modes on four grids."""
from pathlib import Path
import sys
import gzip
import json

import numpy as np

from scripts.strip_si30 import balanced, save, sha, SECTORS, PIN


def rate(rows):
    return np.array([x['rate']-rows[0]['rate'] for x in rows[1:]])


def relative(a,b):
    return float(np.max(np.abs(np.asarray(a)/np.asarray(b)-1)))


def study(data):
    checks={}
    def test(name,value,limit):
        if not np.isfinite(value):
            raise ValueError('Nonfinite '+name)
        if name not in checks or value>checks[name][0]:
            checks[name]=[value,bool(value<=limit)]

    def compare(a,b,kind):
        _,x,u,_=a
        _,y,v,_=b
        test('overlap_deficit',max(1-balanced(i,j) for i,j in zip(u,v,strict=True)),.05)
        if kind:
            test('index',relative([m['neff'] for m in x],[m['neff'] for m in y]),.005)
            test(kind,relative(rate(x),rate(y)),.03 if kind=='mesh' else .05)

    powers=[]
    loss={}
    for src in 'SJ':
        for g in range(4):
            n,rows,eh,_=data[src,g]
            if len(rows)!=4 or eh.shape!=(4,4,81,49) or not np.isfinite(eh).all():
                raise ValueError('Incomplete samples')
            test('unguided',int(any(not 1.44<m['neff']<n for m in rows)),0)
            test('residual',max(m['residual'] for m in rows),1e-8)
            test('electric_tail',max(m['tail'] for m in rows),1e-6)
            test('polarization_impurity',max(1-m['polarization'] for m in rows),np.nextafter(1-.9,0))
            test('floor',abs(rows[0]['rate']),1e-10)
            test('overlap_deficit',max(1-balanced(eh[0],x) for x in eh[1:]),.05)
            alpha=rate(rows)
            test('nonpositive',int(min(alpha)<=0),0)
            test('balance',relative([x['dissipation'] for x in rows[1:]],alpha),1e-5)
            test('perturbation',relative([x['perturbation'] for x in rows[1:]],alpha),.05)
            loss[src,g]=alpha
        for a,b in ((0,1),(1,2),(1,3)):
            compare(data[src,a],data[src,b],'span' if b==3 else 'mesh')
    for g in range(4):
        compare(data['S',g],data['J',g],None)
        s,j=[np.exp(-10*loss[src,g]) for src in 'SJ']
        powers.append([float(s[1]-j[1]),float(s.min()-j.max())])
    ok=all(row[1] for name,row in checks.items() if name!='perturbation')
    return dict(worst_and_pass=checks,eligible=ok,
                rate_per_um_100={s:loss[s,2].tolist() for s in 'SJ'},
                central_minimum_grid_pairs=powers,
                pass_over_two_points=[bool(np.min(v)>.02) if ok else None for v in zip(*powers)])


def read_cases(folder):
    """Review never starts a solve, including for a missing or corrupt stage."""
    import re
    import scipy
    import platform
    from scripts import strip_si30 as worker

    records={}
    for n,src,index,ks in worker.inputs():
        for sector in SECTORS:
            for g in range(4):
                spec=[n,sector,src,g,index,ks]
                ident=dict(spec=spec,rule=PIN,source=sha(worker.__file__),
                           platform=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__)
                tag=f'{n}-{sector}-{src}-{g}'
                p=folder/(tag+'.json.gz')
                e=folder/(tag+'.npy')
                if any(x.is_symlink() or not x.is_file() for x in (p,e)):
                    raise ValueError('Missing or indirect record '+tag)
                rec=json.loads(gzip.decompress(p.read_bytes()))
                if rec['identity']!=ident or rec['fields']!=sha(e):
                    raise ValueError('Stale receipt '+tag)
                rows=rec['rows']
                for row,k in zip(rows,ks,strict=True):
                    if (row['k']!=k or len(row['hashes'])!=3
                            or not all(re.fullmatch('[0-9a-f]{64}',v) for v in row['hashes'])
                            or not 0<=row['tail']<=1 or not 0<=row['polarization']<=1
                            or not row['residual']>=0 or not all(type(v) in (int,float) and np.isfinite(v)
                            for a,v in row.items() if a!='hashes')):
                        raise ValueError('Invalid loss state '+tag)
                fields=np.load(e,allow_pickle=False)
                if fields.dtype!=np.complex128 or fields.shape!=(4,4,81,49):
                    raise ValueError('Invalid aperture '+tag)
                records[n,sector,src,g]=(index,rows,fields,sha(p))
    return records


def score(folder):
    if len(list(folder.glob('*.json.gz')))!=32:
        raise ValueError('Expected 32 complete checkpoints')
    full=read_cases(folder)
    acq=Path(__file__).with_name('strip_si30.py')
    records={f'{n}-{sector}':study({(s,g):full[n,sector,s,g] for s in 'SJ' for g in range(4)})
             for n in (810,830) for sector in SECTORS}
    return dict(rule=PIN,worker=sha(acq),review=sha(__file__),
                checkpoints=[v[-1] for v in full.values()],results=records)


if __name__=='__main__':
    report=score(Path(sys.argv[1]))
    save(Path(sys.argv[2]),report)
    for key,row in report['results'].items():
        print(key,row['eligible'],row['pass_over_two_points'],
              [k for k,v in row['worst_and_pass'].items() if not v[1]])
