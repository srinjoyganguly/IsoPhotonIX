"""Audit two integer covers and independent tangential field derivatives."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from scripts import coating_si30 as m

PLAN = m.PLAN.with_name('cylinder-si30-protocol.json')
PIN = '0625ea33c6e6a816714ea6e3fa8c87a3438394a4606b35f6439d909ae549dd70'
SOURCE = Path(__file__).with_suffix('.cpp')


def matrix(n,d,w,ch):
    u = np.sqrt(n*n-(.5 if ch else 0))
    y = n*n/u if ch==2 else u
    E,H = np.ones(len(w)),y[-1]
    de = dh = np.zeros((6,len(w)))
    for j in [2,1,0]:
        k = j+1
        phase = 2*np.pi*u[k]*d[j]/w
        Y = y[k]
        a,b = np.cos(phase),-1j*np.sin(phase)
        de,dh = a*de+b*dh/Y,b*Y*de+a*dh
        if ch!=2:
            dp = -1j*(b*E+a*H/Y)
            dq = -1j*(a*Y*E+b*H)
            de[j+3] += dp*phase/d[j]
            dh[j+3] += dq*phase/d[j]
            de[j] += (dp*phase-b*H/Y)*n[k]/Y**2
            dh[j] += (dq*phase+b*Y*E)*n[k]/Y**2
        E,H = a*E+b*H/Y,b*Y*E+a*H
    f = y[0]*E-H
    z = y[0]*E+H
    R,T = abs(f/z)**2,4*y[0]*y[-1]/abs(z)**2
    return R,R+T-1,f,(y[0]*de-dh).T


def check(binary):
    rng = np.random.Generator(np.random.PCG64(97106))
    count = 4096
    samples = rng.integers([1100000]*3+[72619]*3+[1450000],
                           [3400001]*3+[171011]*3+[1650001],(count,7))
    raw = ''.join(' '.join(map(str,r))+'\n' for r in samples)
    out = subprocess.check_output([binary],input=raw,text=True)
    result = np.loadtxt(StringIO(out))
    if result.shape!=(count,73) or not np.isfinite(result).all():
        raise ValueError('Invalid interval response')
    x = samples.T/1e6
    n = np.vstack([np.ones(count),x[:3],np.full(count,3.48)])
    d,w = x[3:6],x[-1]
    intervals = result[:,:66].reshape(count,-1,2)
    values,gradients,closure = [],[],[]
    for channel in (0,1,2):
        r,g,f,t = matrix(n,d,w,channel)
        closure.append(np.max(abs(g)))
        values.extend([r[:,None],f.real[:,None],f.imag[:,None]])
        gradients += [False]*3
        if channel!=2:
            values.extend([t.real,t.imag])
            gradients += [True]*12
    y = np.hstack(values)
    gaps = np.maximum(intervals[:,:,0]-y,y-intervals[:,:,1]).clip(0)
    e = result[:,66:69].T
    e /= np.linalg.norm(e,axis=0)
    v = rng.standard_normal(e.shape)
    v -= e*(e*v).sum(0)
    z = rng.uniform(1.9,3.5,count)*e+v*1.8*np.sqrt(rng.random(count))/np.linalg.norm(v,axis=0)
    c = (np.sqrt(31)-2)/3
    r,g,f,_ = matrix(n,d+(2*z+c*z.sum(0))/1000,w,1)
    projection = f.real*result[:,69]+f.imag*result[:,70]
    proven = result[:,72]==1
    errors = [max(*closure,abs(g).max()),gaps[:,~np.array(gradients)].max(),
              gaps[:,gradients].max(),max(0,(result[:,71]-projection).max())]
    if not (np.all(np.array(errors)<=[1e-11,1e-11,1e-7,1e-11]) and proven.any() and
            np.all(r[proven]>.02)):
        raise ArithmeticError(errors)
    return dict(errors=errors,verified=int(proven.sum()))


def compile_solver(folder,bits):
    binary = folder/f'proof{bits}'
    subprocess.run(['g++','-std=c++20','-fsanitize=undefined','-fno-sanitize-recover=all',
                    '-O3' if bits==36 else '-O2',f'-DBITS={bits}',SOURCE,'-o',binary],check=True)
    return binary


def cover(raw):
    counts = [0]*7
    depth = total = 0
    lines = raw.splitlines()
    if len(lines)!=256:
        raise ValueError('Missing prefix')
    for i,line in enumerate(lines):
        p,v,*triples = line.split()
        area = size = 0
        for triple in triples:
            j,k,t = map(int,triple.split(b':'))
            if not (8<=j<=70 and 0<=k<=6 and t>0):
                raise ValueError('Invalid leaf')
            area += t<<(70-j)
            counts[k] += t
            size += t
            depth = max(depth,j)
        if int(p)!=i or area!=1<<62 or int(v)!=2*size-1:
            raise ValueError('Incomplete dyadic cover')
        total += int(v)
    return dict(digest=sha256(raw).hexdigest(),leaves=counts,depth=depth,visited=total)


def run(job):
    folder,bits = job
    binary = compile_solver(folder,bits)
    tests = check(binary)
    log = binary.with_suffix('.log')
    key = (m.sha(binary)+' '+m.sha(SOURCE)+'\n').encode()
    if not log.exists():
        log.write_bytes(key)
    if not log.read_bytes().startswith(key):
        raise ValueError('Stale checkpoint')
    start = len(log.read_bytes().splitlines())-1
    for i in range(start,256):
        row = subprocess.check_output([binary,str(i)])
        with log.open('ab') as out:
            out.write(row)
        print(bits,i,row.split()[1],flush=True)
    return dict(bits=bits,**tests,**cover(log.read_bytes()[len(key):]))


if __name__=='__main__':
    if m.sha(PLAN)!=PIN or m.sha(PLAN.with_name('axis-si30-validation.json.gz'))!=json.loads(PLAN.read_bytes())['parent']:
        raise ValueError('Changed protocol')
    folder = Path(sys.argv[1])
    folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(run,[(folder,b) for b in (36,40)]))
    m.save(Path(sys.argv[2]),dict(plan=PIN,script=m.sha(__file__),cpp=m.sha(SOURCE),
           rows=rows,excluded=all(r['leaves'][0]==0 for r in rows)))
