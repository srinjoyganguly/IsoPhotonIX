"""Two checkpointed quadrature refinements."""
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch

from scripts.axis_si30 import f,m,inputs,integral,converged,ProcessPoolExecutor,np
from scripts import axis_si30 as a

AUDIT = 'beae51daa06dc46f6a992c8d52357484dc9c03013dfcf79ea3e0b6022369dc70'


def chain(job):
    folder,i = job
    x = inputs()[i]
    rows = []
    for k in [32,64,128]:
        path = folder/f'{i}-{k}.json'
        key = [m.sha(__file__),x.tolist(),k]
        if path.exists():
            saved,r = json.loads(path.read_bytes())
            if saved!=key:
                raise ValueError('Stale optimisation')
        else:
            with patch.object(f,'predict',lambda u,n:integral(u,k)[0]):
                r = f.fit(x)
            del r['forecast']
            r['check'] = integral(np.array(r['x']),k).tolist()
            temp = path.with_suffix('.tmp')
            temp.write_text(json.dumps([key,r],allow_nan=False))
            temp.rename(path)
        if r['eligible']:
            x = np.array(r['x'])
        print(i,k,r['iterations'],r['status'],r['eligible'],flush=True)
        rows.append(r)
    check = np.array([integral(x,64),integral(x,128)])
    return [rows,check.tolist(),bool(r['eligible'] and converged(check))]


def design(folder):
    path = f.PLAN.with_name('axis-si30-audit.json.gz')
    d = json.loads(gzip.decompress(path.read_bytes()))
    if m.sha(path)!=AUDIT or d['source']!=m.sha(a.__file__) or not d['passed']:
        raise ValueError('Failed audit')
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(chain,[(folder,i) for i in [0,1]]))
    winner = max((i for i in [0,1] if rows[i][2]),key=lambda i:min(rows[i][1][1][0]),default=None)
    return dict(audit=AUDIT,source=m.sha(__file__),rows=rows,chosen=winner)


if __name__=='__main__':
    m.save(Path(sys.argv[2]),design(Path(sys.argv[1])))
