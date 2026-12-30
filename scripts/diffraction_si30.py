"""Air / periodic isothermal-through-thickness slice / air. TE, exp(-i omega t)."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from scripts import grating_si30 as g

PLAN = g.DOC/'diffraction-si30-protocol.json'
BLOBS = ('8b93622e3a820bed1916d470231f259949166cca 3e6e82e5c304a2ec755e9d05307598ef755f0cc3 '
         '069865ee8bb173a2e847db416517d2b47c955776 5761e484add48b55c4d7777b386059810b7e5a25 '
         'a82674274d92639b6319e97a6386eece8362986c').split()
GRID = np.arange(300,501,50)
H,Q = 2*np.pi*.34/.488,.488/18.6
RISES = (5,25,50,75)


def law(folder,linear):
    from scipy.interpolate import PchipInterpolator
    points = []
    for t,h in zip(GRID,BLOBS,strict=True):
        p = folder if t!=300 else folder.parent/'franta'
        data = (p/f'Franta-{t}K.yml').read_bytes()
        if (hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()!=h or
            f'Temperature {t} K.'.encode() not in data):
            raise ValueError('Changed input')
        w,n,k = np.loadtxt(data.decode().split('data: |')[1].splitlines()).T
        if not (np.all(np.diff(w)>0) and w[0]<.488<w[-1]):
            raise ValueError('Unsupported wavelength')
        points.append(np.interp(.488,w,n+1j*k))
    p = PchipInterpolator(GRID,np.c_[np.real(points),np.imag(points)])
    def sample(t):
        if not np.all((300<=t)&(t<=500)):
            raise ValueError('Unsupported temperature')
        if linear:
            return np.interp(t,GRID,points)
        x = p(t)
        return x[...,0]+1j*x[...,1]
    return sample


def film(n):
    r,p = (1-n)/(1+n),np.exp(1j*H*n)
    return r*(1-p*p)/(1-(r*p)**2),(1-r*r)*p/(1-(r*p)**2)


def slope(index,d):
    t,h = 300+d,1e-4
    n = index(t)
    r,b = film(n)
    src = (index(t+h)**2-index(t-h)**2)*d/(4*h*Q**2)
    k,y = np.sqrt(n*n-Q*Q),np.sqrt(1-Q*Q)
    p = np.exp(1j*k*H)
    u = np.linalg.solve([[1,-1,-p,0],[-y,-k,k*p,0],[0,-p,-1,1],[0,-k*p,k,y]],
                        [1+r,1-r,b,b])
    return src*u[-1]*np.sqrt(y)


def solve(index,d,u,m,audit):
    phi = 2*np.pi*np.arange(32*m)/(32*m)
    eps = index(300+d*(1+u*np.cos(phi)))**2
    j = np.arange(-m,m+1)
    mat = (np.fft.fft(eps)/len(phi))[j[:,None]-j]
    y = np.sqrt(1-(Q*j)**2+0j)
    w,v = np.linalg.eig(mat-np.diag((Q*j)**2))
    k = np.sqrt(w)
    if np.any(k.imag<0):
        raise ArithmeticError('Wrong radiation branch')
    p = np.exp(1j*H*k)
    a = y[:,None]*v+v*k
    b = (y[:,None]*v-v*k)*p
    inc = (j==0)*1.
    f,g = np.split(np.linalg.solve(np.block([[a,b],[b,a]]),np.r_[2*inc,0*inc]),2)
    r,t = v@(f+p*g)-inc,v@(p*f+g)
    err = []
    if audit:
        x,h = np.polynomial.legendre.leggauss(64)
        e = v@(f[:,None]*np.exp(.5j*H*np.outer(k,1+x))+g[:,None]*np.exp(.5j*H*np.outer(k,1-x)))
        loss = (e.conj()*(mat@e)).imag.sum(0)@h*H/2
        err = [np.max(abs(v@(k*(f-p*g))-y*(inc-r))),np.max(abs(v@(k*(p*f-g))-y*t)),
               abs(loss+y.real@(abs(r)**2+abs(t)**2)-1)]
        if u==0:
            err.append(np.max(abs(np.array([r[m],t[m]])-film(index(300+d)))))
    z = t[m+1]*np.sqrt(y[m+1])
    return [z.real,z.imag,*err]


def seal(index):
    a = film(index(np.linspace(300,500,2001)))[1]
    return hashlib.sha256(a.tobytes()).hexdigest()


def acquire(root,linear,d,m):
    if (g.digest(PLAN)!='fde60fbaec1159a68441de04ea3727a1547a91bae151e4d2e74dd125d8078a4d'
        or os.environ.get('CUDA_VISIBLE_DEVICES')!='' or len(os.sched_getaffinity(0))!=1):
        raise ValueError('Check protocol and placement')
    index = law(root,linear)
    path = root/f'{linear}-{d}-{m}'
    path.mkdir(exist_ok=True)
    config = [g.digest(__file__),g.digest(PLAN),seal(index),linear,d,m]
    n = 64 if m==64 else 128
    for i in range(-1,n+1,8):
        out = path/f'{i}.json'
        if out.exists():
            if json.loads(out.read_bytes())[0]!=config:
                raise ValueError('Stale stage')
            continue
        block = [solve(index,d,1e-5 if j<0 else j/n,m,j in (0,n//2,n))
                 for j in range(i,min(i+8,n+1))]
        tmp = out.with_suffix('.tmp')
        tmp.write_text(json.dumps([config,block],allow_nan=False))
        tmp.rename(out)
        print(out,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('linear',type=int,choices=[0,1])
    p.add_argument('d',type=int,choices=RISES)
    p.add_argument('m',type=int,choices=[64,192])
    acquire(**vars(p.parse_args()))
