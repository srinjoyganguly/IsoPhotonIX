"""python -m scripts.risk_si30 OUTPUT.gz. Continuous Gaussian yield exclusion.

Bound only the registered two-layer point and process. Positive deficit
means |P|² - 0.02 |Q|² > 0 where P/Q is the reflected electric amplitude.
Numerical checks use floats. The exclusion uses only integer arithmetic.
"""
from fractions import Fraction
from functools import lru_cache
import gzip
import json
from math import factorial, isqrt
from pathlib import Path
import sys

import numpy as np

from scripts import score_shape_si30 as previous

PLAN = previous.s.PLAN.with_name('risk-si30-protocol.json')
PIN = '5c84286e921cc8c879bab5d30b554a30c050728c412a49d7ec6dd298617f43d0'
S = 1 << 76
WAVES = ('1.450390625','1.649609375')


class Box:
    """Inclusive endpoints in units of 1/S. Floor and ceiling operations."""
    def __init__(self, lo, hi):
        if lo>hi:
            raise ValueError('Empty interval')
        self.lo, self.hi = lo, hi

    def __add__(x,y):
        return Box(x.lo+y.lo, x.hi+y.hi)

    def __sub__(x,y):
        return Box(x.lo-y.hi, x.hi-y.lo)

    def __mul__(x,y):
        p,q,r,t = x.lo*y.lo,x.lo*y.hi,x.hi*y.lo,x.hi*y.hi
        return Box(min(p,q,r,t)//S,-(-max(p,q,r,t)//S))

    def __truediv__(x,y):
        if y.lo<=0:
            raise ValueError('Positive denominator required')
        return x*Box(S*S//y.hi,-(-S*S//y.lo))

    def sqrt(self):
        return Box(isqrt(S*self.lo),isqrt(S*self.hi)+1)


def b(value):
    # Enclose both the stored decimal and the floating-point design.
    x,y = S*Fraction(value),S*Fraction(str(value))
    return Box(min(x,y)//1,-(-max(x,y)//1))


# Machin identity with the alternating-series next term.
def atan(n):
    v = sum((Fraction((-1)**j,(2*j+1)*n**(2*j+1)) for j in range(20)),Fraction(0))
    return b(v)+Box(0,b(Fraction(1,41*n**41)).hi)


PI = b(16)*atan(5)-b(4)*atan(239)
SIGMA = b(13).sqrt()/b(1000)
THRESHOLD = b('.02')


def trig(x, odd):
    # Taylor through degree 32 with bounded 33rd derivative. Phases under 4.
    if not 0<=x.lo<=x.hi<=4*S:
        raise ValueError('Unexpected optical phase')
    q = x*x
    acc = b(0)
    for j in reversed(range(odd,33,2)):
        acc = acc*q+b(Fraction((-1)**(j//2),factorial(j)))
    rem = b(Fraction(4**33,factorial(33))).hi
    return (acc*x if odd else acc)+Box(-rem,rem)


def tables(design, den, wave):
    y0,y1,y2,y3 = [(b(v)*b(v)-b('.5')).sqrt() for v in [1,*design[:2],3.48]]
    a,c,e = (y0-y1)/(y0+y1), (y1-y2)/(y1+y2), (y2-y3)/(y2+y3)
    # P = a + c X + ace Y + e XY, Q = 1 + ac X + ce Y + ae XY.
    # X,Y are the two round-trip phase factors.
    sq = lambda z:z*z
    d0 = sq(a)+sq(c)+sq(a*c*e)+sq(e)-THRESHOLD*(b(1)+sq(a*c)+sq(c*e)+sq(a*e))
    scale = b(2)*(b(1)-THRESHOLD)
    k = scale*a*c*(b(1)+sq(e))
    l = scale*c*e*(b(1)+sq(a))
    p = scale*a*e
    u,v = p*(b(1)+sq(c)),p*(sq(c)-b(1))

    def axis(d,y):
        rate = b(4)*PI*y/b(wave)
        radius = (rate*SIGMA/b(den)).hi
        error = Box(-radius,radius)
        for i in range(1-4*den,4*den,2):
            centre = b(d)+SIGMA*b(Fraction(i,den))
            theta = rate*centre
            # The sine and cosine derivatives are at most one.
            yield trig(theta,0)+error, trig(theta,1)+error

    left = [(d0+k*x,l+u*x,v*y) for x,y in axis(design[2],y1)]
    right = list(axis(design[3],y2))
    return left,right


def masses(den,p):
    # Correlation p/13. The common denominator includes the quadratic bound
    # on the Gaussian exponent over a whole box.
    q = 13
    norm = b(4)/(b(den*den*2)*PI*b(Fraction(q*q-p*p,q*q)).sqrt())
    denom = 2*(q*q-p*p)*den*den
    @lru_cache(maxsize=20000)
    def scaled(z):
        # exp(-x) >= (1-x/2^26)^(2^26). Round down at every step.
        y = S+((-S*z)//(denom<<26))
        if y<=0:
            raise ValueError('Exceeded exponential bound')
        for _ in range(26):
            y = (y*y)//S
        return norm.lo*y//S

    def mass(i,j):
        return scaled(q*(q*(i*i+j*j)-2*p*i*j)+2*q*(q+p))
    return mass


def classify(design,den):
    from itertools import product

    nodes = range(1-4*den,4*den,2)
    grids = [tables(design,den,w) for w in WAVES]
    # Second thickness varies fastest. -1 guarantees success, +1 failure.
    status = np.zeros((len(nodes),len(nodes),2),dtype=np.int8)
    laws = [masses(den,p) for p in (9,0)]
    sums = [[0]*4 for law in laws]
    def edges(d):
        return [b(d)+SIGMA*Box((i-1)*S//den,-(-(i+1)*S//den)) for i in nodes]
    first,second = (edges(d) for d in design[2:4])
    low,high,cap = b('.06').hi, b('.32').lo, b('.35').lo
    for i,j in product(range(len(nodes)),repeat=2):
        a,c = first[i],second[j]
        if min(a.lo,c.lo)<low or max(a.hi,c.hi)>high or a.hi+c.hi>cap:
            continue
        failed = 0
        success = True
        for t,(left,right) in enumerate(grids):
            r,s,u = left[i]
            x,y = right[j]
            f = r+s*x+u*y
            if f.lo>0:
                status[i,j,t] = 1
                failed |= 1<<t
            elif f.hi<=0:
                status[i,j,t] = -1
            success &= f.hi<=0
        if failed or success:
            for row,mass in zip(sums,laws,strict=True):
                row[failed] += mass(nodes[i],nodes[j])
    if any(sum(v)>S for v in sums):
        raise ArithmeticError('Overlapping mass')
    return sums,status


def replay(design,status,observed):
    n,d = previous.s.split(np.array(design))
    z = np.random.Generator(np.random.PCG64(84238)).standard_normal((8192,5))
    draws = [.003*z[:,:1]+.002*z[:,1:3],previous.m.NOISE*z[:,1:3]]
    def matrix(delta):
        r,t = previous.m.matrix(n,d+delta,previous.FRESH[[0,-1]],45,False)
        if not np.max(abs(r+t-1))<=1e-11:
            raise ValueError('Conservation failed')
        return r>.02
    overlaps = []
    for noise,old in zip(draws,observed,strict=True):
        columns,error = previous.process(n,d,noise)
        fail = ~columns.all(1)
        if (8192-fail.sum()!=old['joint'] or error>1e-11 or
                previous.sha256(np.packbits(columns).tobytes()).hexdigest()!=old['mask_sha256']):
            raise ValueError('Changed controls')
        a,c = matrix(noise).T
        if np.any((a|c)&~fail):
            raise ArithmeticError('Missed endpoint')
        overlaps.append([int(x.sum()) for x in (a,c,a&c,a|c,fail)])
    u = 8*(np.arange(len(status))+.5)/len(status)-4
    nodes = np.stack(np.meshgrid(u,u,indexing='ij'),axis=-1)
    hits = matrix(nodes*previous.m.NOISE)
    if np.any((status!=0)&(hits!=(status>0))):
        raise ArithmeticError('Interval and independent Fresnel centre disagree')
    return overlaps


def run():
    path = PLAN.with_name('shape-si30-validation.json.gz')
    selected = PLAN.with_name('shape-si30-design.json.gz')
    prior = json.loads(gzip.decompress(path.read_bytes()))
    if (previous.m.sha(PLAN)!=PIN or previous.m.sha(path)!=json.loads(PLAN.read_bytes())['validation']
            or previous.m.sha(selected)!=prior['design'] or previous.m.sha(previous.__file__)!=prior['script']):
        raise ValueError('Changed registration')
    data = json.loads(gzip.decompress(selected.read_bytes()))
    if data['chosen']!=data['selected']['2'] or data['chosen']!=prior['rows']['2']['selection']:
        raise ValueError('Unexpected coating')
    design = data['best'][str(data['chosen'])]['x']
    out = {}
    for den in (32,64,128):
        sums,status = classify(design,den)
        out[str(4*den)] = sums
        print(4*den,[[v[0]/S,sum(v[1:])/S] for v in sums],flush=True)
    overlaps = replay(design,status,prior['rows']['2']['laws'])
    return dict(protocol=PIN,script=previous.m.sha(__file__),unit_denominator=S,
                masses=out, each='Common then independent. Entire boxes within thickness limits. '
                'Both endpoints pass, short failure only certified, long failure only certified, both failures certified.',
                trials=overlaps,counts='Short, long, overlap, union, all-gate failures of 8192.',
                excluded=[50*sum(v[1:])>S for v in sums])


if __name__=='__main__':
    previous.m.save(Path(sys.argv[1]),run())
