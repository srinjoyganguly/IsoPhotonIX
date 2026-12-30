"""Independent one- and four-layer checks and restartable interval coverage."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from scripts import coating_si30 as m

PLAN = m.PLAN.with_name('four-si30-protocol.json')
PIN = '7f03d2b0fb7f1bfce82fb4e6443368b140c7ade131995a975bf464393e5a6915'
SOURCE = Path(__file__).with_suffix('.cpp')
HEADER = SOURCE.with_name('cylinder_si30.cpp')


def matrix(n,d,w,ch):
    u = np.sqrt(n*n-(.5 if ch else 0))
    y = n*n/u if ch==2 else u
    E,H = np.ones(len(w)),y[-1]
    de = dh = np.zeros((2*len(d),len(w)))
    for j in reversed(range(len(d))):
        k = j+1
        phase = 2*np.pi*u[k]*d[j]/w
        Y = y[k]
        a,b = np.cos(phase),-1j*np.sin(phase)
        de,dh = a*de+b*dh/Y,b*Y*de+a*dh
        if ch!=2:
            dp = -1j*(b*E+a*H/Y)
            dq = -1j*(a*Y*E+b*H)
            de[j+len(d)] += dp*phase/d[j]
            dh[j+len(d)] += dq*phase/d[j]
            de[j] += (dp*phase-b*H/Y)*n[k]/Y**2
            dh[j] += (dq*phase+b*Y*E)*n[k]/Y**2
        E,H = a*E+b*H/Y,b*Y*E+a*H
    f = y[0]*E-H
    z = y[0]*E+H
    R,T = abs(f/z)**2,4*y[0]*y[-1]/abs(z)**2
    return R,R+T-1,f,(y[0]*de-dh).T


def check(binary):
    rng = np.random.Generator(np.random.PCG64(97107))
    count = 4096
    samples = rng.integers([1100000]*4+[72619]*4+[1450000,60000],
                           [3400001]*4+[87873]*4+[1650001,320001],(count,10))
    raw = ''.join(' '.join(map(str,r))+'\n' for r in samples)
    out = subprocess.check_output([binary],input=raw,text=True)
    result = np.loadtxt(StringIO(out))
    if result.shape!=(count,92) or not np.isfinite(result).all():
        raise ValueError('Invalid interval response')
    x = samples.T/1e6
    n = np.vstack([np.ones(count),x[:4],np.full(count,3.48)])
    d,w = x[4:8],x[8]
    intervals = result[:,:84].reshape(count,-1,2)
    single,g,_,_ = matrix(n[[0,1,5]],x[9:],w,0)
    values,gradients,closure = [single[:,None]],[False],[abs(g).max()]
    for channel in (0,1,2):
        r,g,f,t = matrix(n,d,w,channel)
        closure.append(abs(g).max())
        values.extend([r[:,None],f.real[:,None],f.imag[:,None]])
        gradients += [False]*3
        if channel!=2:
            values.extend([t.real,t.imag])
            gradients += [True]*16
    y = np.hstack(values)
    gaps = np.maximum(intervals[:,:,0]-y,y-intervals[:,:,1]).clip(0)
    e = result[:,84:88].T
    e /= np.linalg.norm(e,axis=0)
    v = rng.standard_normal(e.shape)
    v -= e*(e*v).sum(0)
    z = rng.uniform(1.9,3.5,count)*e+v*2.1*np.cbrt(rng.random(count))/np.linalg.norm(v,axis=0)
    c = (np.sqrt(40)-2)/4
    r,g,f,_ = matrix(n,d+(2*z+c*z.sum(0))/1000,w,1)
    projection = f.real*result[:,88]+f.imag*result[:,89]
    proven = result[:,91]==1
    errors = [np.max([*closure,abs(g).max()]),gaps[:,~np.array(gradients)].max(),
              gaps[:,gradients].max(),(result[:,90]-projection).clip(0).max()]
    if not (np.all(np.array(errors)<=[1e-11,1e-11,1e-7,1e-11]) and proven.any() and
            np.all(r[proven]>.02)):
        raise ArithmeticError(errors)
    return dict(errors=errors,verified=int(proven.sum()))


def prepare(folder):
    if (m.sha(HEADER)!='97636a128c231a1a3d2f39a0d457978f331f8c992feafe08385f4ec475b3e9ce'
        or m.sha(PLAN)!=PIN or m.sha(PLAN.with_name('cylinder-si30.json.gz'))!=json.loads(PLAN.read_bytes())['parent']):
        raise ValueError('Changed integer library or protocol')
    folder.mkdir(exist_ok=True)
    path = folder/'cylinder_intervals.h'
    prefix = HEADER.read_bytes().split(b'using T=array<I,3>;')[0]
    if not path.exists():
        with path.open('xb') as out:
            out.write(prefix)
    if path.read_bytes()!=prefix:
        raise ValueError('Stale interval library')


def compile_solver(folder,bits):
    binary = folder/f'cover{bits}'
    subprocess.run(['g++','-std=c++20','-fsanitize=undefined','-fno-sanitize-recover=all',
                    '-O3' if bits==36 else '-O2',f'-DBITS={bits}','-I',folder,SOURCE,'-o',binary],check=True)
    return binary


def verify(line,index):
    p,v,*triples = line.split()
    depth = size = area = 0
    codes = np.zeros(7,dtype=int)
    root = 0 if index<0 else 12
    for triple in triples:
        j,k,t = map(int,triple.split(b':'))
        if not (root<=j<=70 and 0<=k<=6 and 0<t<=5000000):
            raise ValueError('Invalid leaf')
        area += t<<(70-j)
        codes[k] += t
        size += t
        depth = max(depth,j)
    if int(p)!=index or area!=1<<(70-root) or int(v)!=2*size-1 or int(v)>10000000:
        raise ValueError('Incomplete dyadic cover')
    return codes,depth,int(v)


def run(job):
    folder,bits = job
    binary = compile_solver(folder,bits)
    tests = check(binary)
    log = binary.with_suffix('.log')
    key = (m.sha(binary)+m.sha(SOURCE)+m.sha(__file__)).encode()
    def record(line):
        return sha256(key+line).hexdigest().encode()+b' '+line
    cached = log.read_bytes().splitlines(keepends=True) if log.exists() else []
    counts = np.zeros((2,7),dtype=int)
    levels,visits = [0,0],[0,0]
    h = sha256()
    for j in range(4097):
        if j<len(cached):
            line = cached[j][65:]
            if cached[j]!=record(line):
                raise ValueError('Changed checkpoint')
        else:
            line = subprocess.check_output([binary,str(j-1)])
        codes,depth,v = verify(line,j-1)
        if j>=len(cached):
            with log.open('ab') as out:
                out.write(record(line))
        h.update(line)
        i = int(j>0)
        levels[i] = max(levels[i],depth)
        visits[i] += v
        counts[i] += codes
        if j%32==0 or codes[0]:
            print(bits,j,v,visits[i],counts[i,0],flush=True)
    return dict(bits=bits,**tests,digest=h.hexdigest(),leaves=counts.tolist(),depth=levels,visits=visits)


if __name__=='__main__':
    folder = Path(sys.argv[1])
    prepare(folder)
    with ProcessPoolExecutor(2) as pool:
        runs = list(pool.map(run,[(folder,b) for b in (36,40)]))
    flags = [all(not r['leaves'][i][0] for r in runs) for i in (0,1)]
    m.save(Path(sys.argv[2]),dict(plan=PIN,script=m.sha(__file__),cpp=m.sha(SOURCE),
           rows=runs,excluded=flags))
