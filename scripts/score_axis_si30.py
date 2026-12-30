"""Paired 2048-wavelength validation and separate earlier edge bounds."""
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from scripts import fit_axis_si30 as search

m,p = search.m,search.a.prior
PIN = 'd297ad3cf3d09f1ac72729b0e67d8a6ae0fb01cb9767fdda75bd3885dd0f6036'
W = (29697+2*np.arange(2048))/20480


def one(x):
    draws = np.random.Generator(np.random.PCG64(84241)).standard_normal((8192,4))
    with patch.object(p.old,'FRESH',W):
        row,success = p.old.assess(x,draws,None)
    for law in row['laws']:
        for k in ('gain','loss'):
            del law[k]
    return row,np.array(success)


def score():
    file = search.f.PLAN.with_name('axis-si30-design.json.gz')
    d = json.loads(gzip.decompress(file.read_bytes()))
    j = d['chosen']
    if m.sha(file)!=PIN or d['source']!=m.sha(search.__file__) or j is None or not d['rows'][j][2]:
        raise ValueError('Invalid selection')
    x = np.array(d['rows'][j][0][-1]['x'])
    with search.ProcessPoolExecutor(2) as pool:
        bound = pool.submit(p.bound,x)
        cases = [pool.submit(one,y) for y in [x,*search.inputs()]]
        rows,mask = zip(*(case.result() for case in cases))
    pairs = [np.stack([(mask[0]&~b).sum(1),(b&~mask[0]).sum(1)],1).tolist() for b in mask[1:]]
    return dict(pin=PIN,script=m.sha(__file__),rows=rows,pairs=pairs,proof=bound.result())


if __name__=='__main__':
    m.save(Path(sys.argv[1]),score())
