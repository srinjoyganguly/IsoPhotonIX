"""Independent checks of a frozen three-layer design, including continuous failure."""
from fractions import Fraction
import gzip
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts import third_si30 as fit

m,old,s = fit.m,fit.old,fit.s
PIN = '89aeb2ae07e5163a8f2a3d6099228f3c3f7a55617a0ebb471e2ec765817d9539'
W = (14849+2*np.arange(1024))/10240
CPP = Path(__file__).with_name('third_si30.cpp')


def selected():
    f = fit.PLAN.with_name('third-si30-design.json.gz')
    d = json.loads(gzip.decompress(f.read_bytes()))
    if (m.sha(f)!=PIN or d['protocol']!=fit.PIN or d['source']!=m.sha(fit.__file__) or
        m.sha(old.__file__)!='23cb517c67ca95cd7e1427c23408c4d8bf0f212451811de7ef5c449a2695bc3c' or
        m.sha(CPP.with_name('class_si30.cpp'))!='8b7caf22e6e6f168a03a7418c9bb4f3d40585ef47b11cc9207199297f8e2f5ed'):
        raise ValueError('Changed selection or controls')
    row = d['selection']
    if not row or not row['eligible'] or not d['outcomes'][192+d['chosen']][2]:
        raise ValueError('No eligible selection')
    x = np.array(row['x'])
    n,t = s.split(x)
    if (min(np.diff(np.sort(n[1:-1])))<.001 or min(n[1:-1])<1.1 or max(n[1:-1])>3.4 or
        min(t)<m.LOW-1e-12 or sum(t)>m.TOTAL+1e-12 or max(t)>.32-3.5*m.NOISE+1e-12):
        raise ValueError('Manufacturing margins')
    return x


def bound(x):
    rng = np.random.Generator(np.random.PCG64(95082))
    codes = rng.integers(-4000000,4000001,size=(4096,3))
    body = ''.join(' '.join(map(str,z))+'\n' for z in codes)
    n,d = s.split(x)
    proofs = []
    with TemporaryDirectory() as path:
        binary = Path(path)/'verify'
        for bits in (36,40):
            flags = ['-O3'] if bits==36 else ['-O2','-fsanitize=undefined','-fno-sanitize-recover=all']
            subprocess.run(['g++','-std=c++20',*flags,'-DBITS='+str(bits),CPP,'-o',binary],check=True)
            lines = ''
            for value in x[:6]:
                a,b = [Fraction(v)*(1<<bits) for v in (float(value),str(float(value)))]
                lines += f'{min(a,b)//1} {-(-max(a,b)//1)}\n'
            for shared in (1,0):
                cov = 9*shared+np.eye(3)*(13-9*shared)
                perturbed = d+codes@np.linalg.cholesky(cov).T/1.e9
                R,T = m.matrix(n,perturbed,W[[0,-1]],45,False)
                for depth in (7,8):
                    out = subprocess.check_output([binary,str(shared),str(depth)],text=True,input=lines+body)
                    rows = out.splitlines()
                    intervals = np.loadtxt(rows[:-1]).reshape(len(codes),2,2)
                    gap = float(max(0,(intervals[:,:,0]-R).max(),(R-intervals[:,:,1]).max()))
                    if not np.isfinite(intervals).all() or max(gap,abs(R+T-1).max())>1e-11:
                        raise ArithmeticError('Discrepant interval solver')
                    mass,nodes,leaves,unresolved = map(int,rows[-1].split())
                    proofs.append([bits,shared,depth,gap,nodes,leaves,unresolved,mass/(1<<bits)])
    return proofs


def score():
    two,three = fit.controls()
    x = selected()
    draws = np.random.Generator(np.random.PCG64(84240)).standard_normal((8192,4))
    with patch.object(old,'FRESH',W):
        control,a = old.assess(two,draws,None)
        prior,b = old.assess(three,draws,a)
        result,c = old.assess(x,draws,a)
    for law,u,v in zip(result['laws'],b,c,strict=True):
        law['vs_three'] = [int((v&~u).sum()),int((u&~v).sum())]
    proof = bound(x)
    return dict(design=PIN,script=m.sha(__file__),cpp=m.sha(CPP),numpy=np.__version__,
                two=control,three=prior,choice=result,forecast96=fit.predict(x,96).tolist(),
                proof=proof,excluded=[all(t[-1]>.02 for t in proof if t[1]==i) for i in (1,0)])


if __name__=='__main__':
    m.save(Path(sys.argv[1]),score())
