"""Necessary resonance intervals from Jellison loss peaks for passive Lorentz sums."""
from decimal import Decimal, localcontext
from fractions import Fraction as F
import gzip
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from scripts import shape_mat01 as source

PLAN = source.DOC/"envelope-mat01-plan.json"
PIN = "64428c1a5c265156c71e2af50db28b43820fcc9a114e92f62d019f83ce474548"
PM = 10**6  # per micrometre


def last_true(ok):
    """Last positive integer in a prefix, or zero for the empty prefix."""
    lo,hi = 0,1
    while ok(hi):
        lo,hi = hi,2*hi
    while hi-lo>1:
        mid = (lo+hi)//2
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return lo


def interval(x,r):
    # q0 <= r requires (b²-x)² <= r. Round the wavelength outwards to 1 pm.
    # For integer m >= 1 the minimum of (b²-x)²+x b²/m² over b is
    # x²(4m²-1)/(4m⁴), attained at b²=x(1-1/(2m²)).
    if r<=0 or x<=0:
        raise ValueError("Invalid centre or radius")
    def b2(t):
        return F(PM**2,t*t)
    lo = last_true(lambda t:b2(t)>=x and (b2(t)-x)**2>=r)
    hi = None if x*x<=r else 1+last_true(lambda t:b2(t)>=x or (b2(t)-x)**2<r)
    quality = last_true(lambda m:x*x*(4*m*m-1)>=4*r*m**4)
    return lo,hi,quality


def verify_interval(x,r,region):
    # Reverse the tests at both reported endpoints and their inward neighbours.
    lo,hi,m = region
    def signed(t):
        return PM**2-x*t*t
    def gap(t):
        return signed(t)**2-r*t**4
    def quality(j):
        if not j:
            return True
        y = x-x/(2*j*j)
        return (x-y)**2+x*y/(j*j)>=r
    if (signed(lo)<0 or gap(lo)<0 or (signed(lo+1)>=0 and gap(lo+1)>=0)
        or (hi is None)!=(r>=x*x) or not quality(m) or quality(m+1)):
        raise ArithmeticError("Lower or damping boundary")
    if hi is not None and (signed(hi)>0 or gap(hi)<0 or
                           (signed(hi-1)<=0 and gap(hi-1)>=0)):
        raise ArithmeticError("Upper boundary")


def limits(rows,rounded):
    return [(1/w**2,*source.bounds((w,n,k),rounded)[:2]) for w,n,k in rows]


def triple(bounds,i,j,k):
    # Wavelengths increase, squared frequencies decrease.
    left,_,a = bounds[i]
    x,y,_ = bounds[j]
    right,_,b = bounds[k]
    if not left>x>right or not y>0:
        raise ValueError("Invalid loss triple")
    weight = (x-right)/(left-right)
    ratio = (weight*a+(1-weight)*b)/y
    if ratio<=0:
        raise ValueError("Nonpositive endpoint")
    return ratio,(left-x)*(x-right)


def decimal_check(rows,rounded,idx,ratio,d):
    def D(v):
        return Decimal(v.numerator)/Decimal(v.denominator)
    def near(a,b):
        return abs(a-D(b))<=Decimal("1e-48")*max(1,abs(a))
    with localcontext() as ctx:
        ctx.prec = 60
        dn = Decimal(100+5*rounded)/10000
        dk = Decimal(5+5*rounded)/10000
        points = []
        for pos,sign in zip(idx,(1,-1,1),strict=True):
            wave,n,k = map(D,rows[pos])
            points.append(((1/wave)**2,wave*(n+sign*dn)*(k+sign*dk)))
        (l,a),(x,y),(h,b) = points
        relative = (a-(l-x)*(a-b)/(l-h))/y
        if not near(relative,ratio) or (relative<1)!=(ratio<1) or not near(l*x+x*h-x*x-l*h,d):
            raise ArithmeticError("Loss or frequency bound")
        if ratio<1 and not near((l-x)*(x-h)/(1/relative-1),ratio*d/(1-ratio)):
            raise ArithmeticError("Radius")


def disjoint(regions):
    # Regions are (row index, lower pm, upper pm or infinity).
    def key(item):
        return float("inf") if item[2] is None else item[2]
    end = -1
    chosen = []
    for row,lo,hi in sorted(regions,key=key):
        if lo>end:
            chosen.append(row)
            end = hi if hi is not None else float("inf")
    # Independent longest path starting at each centre in decreasing lower bound.
    counts = []
    for row,lo,hi in sorted(regions,key=lambda item:-item[1]):
        counts.append((lo,1+max((n for first,n in counts if hi is not None and first>hi),default=0)))
    if len(chosen)!=max((n for _,n in counts),default=0):
        raise ArithmeticError("Disjoint count")
    return chosen


def assess(rows,ids,rounded):
    bounds = limits(rows,rounded)
    total = constrained = 0
    best = {}
    for i,j,k in combinations(ids,3):
        rho,d = triple(bounds,i,j,k)
        decimal_check(rows,rounded,(i,j,k),rho,d)
        total += 1
        if rho<1:
            constrained += 1
            r = rho*d/(1-rho)
            if j not in best or r<best[j][0]:
                best[j] = (r,i,k,rho)
    entries,regions = [],[]
    for j in ids:
        if j not in best:
            entries.append([j])
            continue
        r,i,k,rho = best[j]
        x = bounds[j][0]
        one,four = interval(x,r),interval(x,4*r)
        verify_interval(x,r,one)
        verify_interval(x,4*r,four)
        entries.append([j,i,k,one,four,int(750000*(1-rho))])
        regions.append((j,*one[:2]))
    return dict(rounded=rounded,total=total,constrained=constrained,
                entries=entries,disjoint=disjoint(regions))


def controls(rows):
    rng = np.random.Generator(np.random.PCG64(745840))
    freq = 1/np.array([float(row[0]) for row in rows])
    i,j,k = np.array(list(combinations(range(len(rows)),3))).T
    x = freq**2
    left,right = x[i]-x[j],x[j]-x[k]
    w,d = right/(left+right),left*right
    peak = np.zeros(5)
    count = 0
    for seed in range(256):
        size = 1+seed%8
        b = rng.uniform(.9,1.65,(size,1))
        gamma = np.exp(rng.uniform(-7.,-.5,(size,1)))
        strength = rng.uniform(.01,1.,(size,1))
        pole = b**2-x-1j*gamma*freq
        index = np.sqrt(2.25+np.sum(strength*b**2/pole,axis=0))
        signal = index.real*index.imag/freq
        q = (b**2-x)**2+gamma**2*x
        parts = .5*strength*b**2*gamma/q
        mix = parts[:,j]/signal[j]
        ratio = (w*signal[i]+(1-w)*signal[k])/signal[j]
        lower = q[:,j]/(q[:,j]+d)
        witness = lower.min(axis=0)
        # q <= 4R is equivalent to q/(q+D) <= 4rho/(1+3rho).
        include = lower<=4*ratio/(1+3*ratio)
        fraction = np.sum(include*mix,axis=0)
        observed = np.array([abs(parts.sum(axis=0)/signal-1).max(),
                abs((w*q[:,i]+(1-w)*q[:,k])/(q[:,j]+d)-1).max(),
                (np.sum(mix*lower,axis=0)-ratio).max(),
                (witness-ratio).max(),(.75*(1-ratio)-fraction).max()])
        if not np.isfinite(observed).all() or np.max(observed)>1e-10:
            raise ArithmeticError((seed,observed))
        count += np.sum(ratio<1)
        peak = np.maximum(peak,observed)
    return dict(size=256,active=int(count),errors=peak.tolist())


def run():
    spec = json.loads(PLAN.read_bytes())
    if (source.digest(PLAN)!=PIN or source.digest(source.__file__)!=spec["source"]
            or source.digest(PLAN.with_name("shape-mat01.json.gz"))!=spec["prior"]):
        raise ValueError("Plan changed")
    rows = source.source()
    cases = dict(train=[j for j in range(21) if j%3!=1],held=range(1,21,3),all=range(21))
    return dict(plan=PIN,script=source.digest(__file__),controls=controls(rows),
                cases={name:[assess(rows,ids,t) for t in (False,True)] for name,ids in cases.items()})


if __name__=="__main__":
    data = json.dumps(run(),allow_nan=False,separators=(",",":"))
    with Path(sys.argv[1]).open("xb") as out:
        out.write(gzip.compress(data.encode(),mtime=0))
