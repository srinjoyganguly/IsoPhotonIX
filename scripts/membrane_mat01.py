"""Bound thermal changes for bare membranes with arbitrary nonnegative thickness."""
from pathlib import Path
import gzip
import json
import sys

import numpy as np

from scripts import pupil_mat01 as p

PAD = 2e-10
H = np.longdouble
PI = np.arccos(H(-1))
WAVE = H('.488')
MARKERS = [3,111]


def power(n,d):
    r = ((1-n)/(1+n))**2
    z = np.exp(2j*np.pi*n*d/.488)
    value = abs((1-r)*z/(1-r*z*z))**2
    # Independent characteristic matrix with extended intermediate precision.
    u = np.asarray(n,np.clongdouble)
    phase = 2*PI*u*d/WAVE
    other = abs(2/(2*np.cos(phase)-1j*(u+1/u)*np.sin(phase)))**2
    if np.max(abs(value-other))>1e-10:
        raise ArithmeticError("Power comparison")
    return value


def limits(n,d):
    r = ((1-n)/(1+n))**2
    a = 4*np.pi*n.imag/.488
    b = 4*np.pi*n.real/.488
    v = np.exp(-a*d)
    z = abs(r)*v
    upper = abs(1-r)**2*v/(1-z)**2
    return upper, upper*(a+2*np.hypot(a,b)*z/(1-z))


def cover(t,y,n,weight,gate):
    # The weighted difference is affine in any fixed spatial distribution.
    h = np.array([weight,weight-1])
    if (not np.all(n.imag>0) or not np.all(n.real>0) or np.min(t)<300 or
        not 0<weight<1 or abs(h).sum()!=1):
        raise ValueError("Preconditions")
    lower = h@y-h[0]*limits(n,10.)[0][0]-PAD
    alpha = (t-300)*1e-6
    stack = [(0.,10.,0.,10.)]
    count = 0
    worst = 1.
    while stack and count<200000:
        a,b,c,d = stack.pop()
        count += 1
        mid,slope = (a+b)/2,(c+d)/2
        left,right = a*(1+c*alpha),b*(1+d*alpha)
        limit,derivative = limits(n,left)
        centre = power(n,(left+right)/2)
        half = derivative*(right-left)/2
        upper = np.minimum(limit,centre+half)
        floor = np.maximum(0,centre-half)
        gap = h@y-h[0]*upper[0]-h[1]*floor[1]-PAD
        if gap>gate:
            lower = min(lower,gap)
            continue
        sample = h@(y-power(n,mid*(1+slope*alpha)))
        worst = min(worst,sample)
        if sample<gate-PAD:
            return dict(count=count,witness=[mid,slope,sample],passed=False)
        if np.max(right-left)<=1e-8:
            return dict(count=count,unresolved=True,passed=False)
        if b-a>b*(d-c)*max(alpha):
            stack.extend(((a,mid,c,d),(mid,b,c,d)))
        else:
            stack.extend(((a,b,c,slope),(a,b,slope,d)))
    return dict(count=count,lower=lower if not stack else None,sample=worst,
                passed=bool(not stack and lower>gate))


def phase(low,high):
    a,b = np.cos(low),np.cos(high)
    def includes(start):
        return np.ceil((low-start)/(2*PI))<=np.floor((high-start)/(2*PI))
    return np.where(includes(PI),-1.,np.minimum(a,b)),np.where(includes(0),1.,np.maximum(a,b))


def sensitivity(law,t,y,symbol):
    # For this monotone table both PCHIP and linear interpolation are monotone.
    points = law(p.w.GRID)
    if np.any(np.diff(points.real)<=0) or np.any(np.diff(points.imag)<=0):
        raise ValueError("Unbounded optical variation")
    eps = H('1.4')*symbol
    start,end = t-eps,t+eps
    lo,hi = np.array([law(np.array(a,float)) for a in (start,end)],np.clongdouble)
    n = (lo+hi)/2
    r = (1-n)/(1+n)
    # Bound changes of the Fresnel factor and then of its square.
    radius = abs(hi-lo)/((1+lo.real)*abs(1+n))
    radius *= 2*abs(r)+radius
    c = r*r
    rho = abs(c)
    angle = np.angle(c)
    a,b = radius/abs(1-c),radius/(1-rho)
    if not np.all((a<1)&(b<1)&(lo.imag>0)):
        raise ValueError("Interface bound")

    def limit(v,z):
        # Monotone increasing in attenuation factor v and in phase cosine z.
        return abs(1-c)**2*v/(1+(rho*v)**2-2*rho*v*z)

    def box(left,right):
        u = H(left)
        v = H(right)*(1+(end-300)/100000)
        lower,upper = phase(4*PI*lo.real*u/WAVE+angle,4*PI*hi.real*v/WAVE+angle)
        bottom = limit(np.exp(-4*PI*hi.imag*v/WAVE),lower)*((1-a)/(1+b))**2-PAD
        top = limit(np.exp(-4*PI*lo.imag*u/WAVE),upper)*((1+a)/(1-b))**2+PAD
        for index,d in ((lo,u),(lo,v),(n,(u+v)/2),(hi,u),(hi,v)):
            x = 2*PI*index*d/WAVE
            power = abs(2/(2*np.cos(x)-1j*(index+1/index)*np.sin(x)))**2
            if np.any((power<bottom)|(power>top)):
                raise ArithmeticError("Phase enclosure")
        return bottom,top

    tail = limit(np.exp(-4*PI*lo.imag*10/WAVE),1)*((1+a)/(1-b))**2+PAD
    observed = y[0]-y[1]-symbol*H('.005')
    out = []
    for gate in (.025,.04):
        stack = [(0,10)]
        count = 0
        worst = (observed-tail[0])/2
        while stack and count<200000:
            x,z = stack.pop()
            count += 1
            lower,upper = box(x,z)
            delta = (observed-upper[0]+lower[1])/2
            if delta>gate:
                worst = min(worst,delta)
                continue
            if z-x<=1e-7:
                stack.append((x,z))
                break
            mid = (x+z)/2
            stack.extend(((x,mid),(mid,z)))
        out.append([gate,count,float(worst) if not stack else None,stack[-1] if stack else None])
    return out


def review(root):
    prior,meta = p.history()
    t,y,_ = p.prev.observations(root/'Schmotz.pdf')
    direct,symbols = [],[]
    for linear in (0,1):
        index = p.w.law(root/'thermodiffraction',linear)
        if p.w.seal(index)!=meta['curves'][linear]:
            raise ValueError("Optical law")
        n = index(t)
        e = power(n,.34)-y
        prev = [int(sum(abs(e)<=.025)),max(abs(e)),max(abs(e-e[t.argmin()]))]
        np.testing.assert_allclose(prev,prior['static'][linear][:3],rtol=0,atol=1e-9)
        t0,y0 = t[MARKERS],y[MARKERS]
        for weight in (.47,.5):
            for gate in (.025,.04):
                result = cover(t0,y0,n[MARKERS],weight,gate)
                direct.append([linear,weight,gate,result])
        for extra in (0,1):
            symbols.append([linear,extra,sensitivity(index,t0.astype(H),y0.astype(H),extra)])
    return dict(script=p.g.digest(__file__),source=p.PIN,results=direct,symbols=symbols)


if __name__=="__main__":
    data = json.dumps(review(Path(sys.argv[1])),allow_nan=False,separators=(",",":"))
    with Path(sys.argv[2]).open("xb") as stream:
        stream.write(gzip.compress(data.encode(),mtime=0))
