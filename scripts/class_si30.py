"""Review the full dyadic cover and check power and curvature independently."""
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

from scripts import score_shape_si30 as p

PLAN = p.s.PLAN.with_name('class-si30-protocol.json')
PIN = 'e6b1b10a230d73be945494fc6b4f3e43931ba891e8450691938755904333327f'
CPP = Path(__file__).with_suffix('.cpp')


def cover(raw):
    rows = raw.splitlines()
    if len(rows)!=256:
        raise ValueError('Missing subtrees')
    max_depth = leaves = 0
    counts = [0]*16
    for j,row in enumerate(rows):
        block,visits,*parts = row.split()
        area = 0
        for triple in parts:
            level,reason,size = map(int,triple.split(b':'))
            if not 8<=level<=64 or not 0<=reason<16 or size<=0:
                raise ValueError('Bad leaf entry')
            max_depth = max(max_depth,level)
            leaves += size
            counts[reason] += size
            area += size<<(64-level)
        if area!=1<<56 or int(block)!=j or int(visits)!=2*leaves-j-1:
            raise ValueError('Missing or overlapping leaf counts')
    return dict(digest=sha256(raw).hexdigest(),depth=max_depth,leaves=counts,visited=int(visits))


def check(binary):
    rng = np.random.Generator(np.random.PCG64(95115))
    data = rng.integers([1100000]*2+[60000]*2+[1450000,0],
                        [3400001]*2+[254166]*2+[1650001,3],size=(4096,6))
    text = ''.join(' '.join(map(str,row))+'\n' for row in data)
    out = subprocess.check_output([binary],input=text,text=True)
    bounds = np.fromstring(out,sep=' ').reshape(len(data),4,2)
    error = []
    shifts = np.array([[0,0],[2,0],[0,2],[1,1],[-1,-1],[1,-1],[-1,1]])
    for row in data:
        t,tm = p.s.CHANNELS[row[-1]]
        x = np.r_[row[:4]/1e6,0.]
        n,d = p.s.split(x)
        w = row[4:5]/1e6
        axial = np.sqrt(n*n-np.sin(np.radians(t))**2)
        adm = n*n/axial if tm else axial
        R,T = p.m.matrix(n,d+shifts*w/(8*axial[1:3]),w,t,tm)
        reference = p.s.response(x,w,np.zeros((1,2)),t,tm)[0][0,0]
        # At most second harmonics in each phase. These shifts give
        # exact second derivatives of the power ratio in exact arithmetic.
        f = (4*adm[0]*adm[-1]*R/T).ravel()
        error.append([abs(R[0,0]-reference),max(abs(R+T-1).ravel()),R[0,0],
            f[1]-f[0],f[2]-f[0],(f[3]+f[4]-f[5]-f[6])/2])
    all_values = np.asarray(error)
    v = all_values[:,2:]
    gap = np.maximum(v-bounds[:,:,1],bounds[:,:,0]-v).max(0)
    maximum = all_values[:,:2].max(0)
    if not (np.all(maximum<=1e-11) and gap[0]<=1e-11 and np.all(gap[1:]<=1e-5)):
        raise ArithmeticError((maximum,gap))
    return [*maximum,*np.maximum(0,gap)]


def verify(folder):
    if p.m.sha(PLAN)!=PIN or p.m.sha(p.s.PLAN.with_name('shape-si30-validation.json.gz'))!=json.loads(PLAN.read_bytes())['parent']:
        raise ValueError('Changed protocol')
    result = []
    for bits in (36,40):
        binary = folder/f'c{bits}'
        digests = binary.with_suffix('.txt').read_text().split()
        if digests[::2]!=[p.m.sha(binary),p.m.sha(CPP)]:
            raise ValueError('Changed compiler output')
        raw = binary.with_suffix('.log').read_bytes()
        repeat = subprocess.check_output([binary,'0','256','64','300000000'])
        if repeat!=raw:
            raise ValueError('Different replay')
        result.append(dict(bits=bits,errors=check(binary),**cover(raw)))
    def phi(x):
        return math.exp(-x*x/2)/math.sqrt(2*math.pi)
    return dict(protocol=PIN,source=p.m.sha(CPP),review=p.m.sha(__file__),proof=result,
                failure_lower=2*phi(2)/5-4*phi(3.5)/3.5,
                excluded=all(x['leaves'][0]==0 for x in result))


if __name__=='__main__':
    d = verify(Path(sys.argv[1]))
    p.m.save(Path(sys.argv[2]),d)
    print(d)
