"""Diffusion of a sinusoidal temperature contrast. Times in ns, lengths in µm."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts import heat_volume

DOC = Path(__file__).resolve().parents[1]/'docs/verification'
PLAN = 'd4ba4b6497ce8d746c2beb0da48e7b06d0da6cbb47bd82a879eae407926bc6b8'
C = 2329*20.050/.0280855
L = 18.6
TIMES = np.arange(40,440,40)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def tau(k):
    return 1e9*C*(L*1e-6)**2/(4*np.pi**2*k)


def means(k,p):
    t = tau(k)/p
    return np.array([t/d*(np.exp(-x/t)-np.exp(-(x+d)/t))
                     for x,d in [*((v,40) for v in TIMES),(600,200),(800,200)]])


def profiles(m):
    a = m[:10]
    b = m[10:,None]
    return (a[1:]-b)/(a[0]-b)


def check(k,n):
    dt = 8/n
    mode = np.cos((np.arange(n)+.5)*np.pi/(2*n))
    d = heat_volume.solve([L/4,1,.34],np.zeros((n,1,1)),k,C,
        300+mode[:,None,None],[300]*6,[0,np.inf,0,0,0,0],dt*1e-9,125*n)
    t = d['time_s']*1e9
    u = d['temperature_k'][:,:,0,0]-300
    a = u@mode/(mode@mode)
    eigen = 4*np.sin(np.pi/(4*n))**2*k/C/(L*1e-6/(4*n))**2
    exact = (1+eigen*dt*1e-9)**-np.arange(len(t))
    q = d['outward_w'].sum(axis=1)
    return [float(np.max(abs(u-exact[:,None]*mode))),
            float(np.max(abs(a-np.exp(-t/tau(k))))),
            float(np.sum(abs(q+d['storage_w']))/q.sum())]


def forecast():
    path = DOC/'grating-si30-protocol.json'
    if digest(path)!=PLAN or digest(heat_volume.__file__)!=json.loads(path.read_bytes())['solver']:
        raise ValueError('Different protocol or solver')
    rows = {}
    for k in (109,136,163,99,108,117):
        errors = [check(k,n) for n in (32,64)]
        ok = (all(a<=1e-8 and c<=1e-8 for a,b,c in errors) and
              errors[1][1]<=.001 and errors[0][1]>=1.75*errors[1][1])
        curves = [profiles(means(k,p)) for p in (1,2)]
        rows[k] = dict(tau=tau(k),errors=errors,passed=ok,signals=np.round(curves,10).tolist())
    return dict(plan=PLAN,script=digest(__file__),models=rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    r = forecast()
    with args.output.open('x') as f:
        json.dump(r,f,separators=(',',':'),allow_nan=False)
    print([(k,v['passed'],v['tau']) for k,v in r['models'].items()])
    print(digest(args.output))
