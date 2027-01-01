"""Normal-incidence quarter-wave mirror audit. Lengths in nm."""
from fractions import Fraction as F
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from backend import periodic
from scripts.check_silicon_intersections import DOC, checked

PLAN = "1f0b4e9f3e9d7c129ed8c1ed37313d561184076c19487c12f10c2cb8d934f16f"
W = 1550
H,L = 3.39+12.2e-6j,2.01+6.54e-6j
N = np.arange(1,17)
K = 2*np.pi/W
QUAD = np.polynomial.legendre.leggauss(16)


def stack(pairs,rounded,variant):
    n = np.tile([H,L],pairs)
    d = np.tile([114.,193.],pairs) if rounded else W/(4*n.real)
    if variant&1:
        n,d = n[::-1],d[::-1]
    ports = (3.45,1.) if variant&2 else (1.,3.45)
    return n,d,*ports


def propagation(n,d,a,b):
    y = np.array([1.,b],complex)
    for z,t in zip(n[::-1],d[::-1],strict=True):
        delta = K*z*t
        c,s = np.cos(delta),-1j*np.sin(delta)
        y = np.array([[c,s/z],[z*s,c]])@y
    e,h = y
    return np.array([a*e-h,2*a])/(a*e+h)


def match(n,d,a,b):
    # Amplitudes referenced to the illuminated face, from E,H continuity.
    phase = np.exp(1j*K*n*d)
    size = 2*(len(n)+1)
    matrix = np.zeros((size,size+2),complex)
    for j,(u,v,p) in enumerate(zip([a,*n],[*n,b],[1,*phase],strict=True)):
        matrix[2*j:2*j+2,2*j:2*j+4] = [[p,1/p,-1,-1],[u*p,-u/p,-v,v]]
    x = np.linalg.solve(matrix[:,1:-1],-matrix[:,0])
    f,g = x[1:-1].reshape(-1,2).T
    # Separately integrate dielectric heating relative to incident energy flux.
    u,w = QUAD
    t = np.exp(1j*np.pi/W*(d*n)[:,None]*(1+u))
    energy = abs(f[:,None]*t+g[:,None]/t)**2@w
    loss = np.pi/W*(n*n).imag*d*energy/a
    return x[[0,-1]], loss


def power(pair,a,b):
    r,t = abs(pair)**2
    return np.array([r,t*b/a,1-r-t*b/a])


def native(n,d,a,b,tm):
    spec = dict(study_type="periodic-tm" if tm else "periodic-te",period_um=.2,
                top_index=a,bottom_index=b,wavelength_um=[W/1000],half_orders=1,device="cpu",
                layers=[dict(thickness_um=t/1000,ridge_index=x,groove_index=x,fill=1.)
                        for x,t in zip(n,d,strict=True)])
    row = periodic.solve_periodic(spec)["samples"][0]
    if not row["valid"]:
        raise ValueError(row["reason"])
    coeff = np.array([complex(row[k+"_real"][1],row[k+"_imag"][1]) for k in ("r","t")])
    if tm:
        coeff *= [-1,a/b]
    return coeff,np.array([row["R"],row["T"],0.])


def score(n,d,a,b,exact):
    e,loss = match(n,d,a,b)
    v = propagation(n,d,a,b)
    powers = power(e,a,b)
    errors = [max(abs(e-v)),max(abs(powers-power(v,a,b))),abs(loss.sum()-powers[2])]
    if not (np.isfinite(powers).all() and np.all(powers>0) and np.all(loss>0)):
        raise ArithmeticError("Passive stack")
    q = n.real
    base,_ = match(q,d,a,b)
    expected = power(base,a,b)
    for tm in (False,True):
        wave,rat = native(q,d,a,b,tm)
        errors.extend((max(abs(wave-base)),max(abs(rat-expected))))
    if exact:
        y = b*np.prod(q[::2]/q[1::2])**2
        errors.append(abs(((a-y)/(a+y))**2-expected[0]))
    return [*powers,loss[q==H.real].sum(),loss[q==L.real].sum()],errors


def enclosure():
    """Rational bounds from the outgoing fields. Include independent errors per layer."""
    pi = F(22,7)  # strict upper bound only
    h,l = (F("3.385"),F("3.395"),F("0.00001225"),114), (F("2.005"),F("2.015"),F("0.000006545"),193)
    lo,hi = F("3.445"),F("3.455")
    delta = F(".015")
    for p,q,k,t in (h,l):
        x,y = min(t-F(1,2),F(W,4)/q),t+F(1,2)
        if not (4*x*q<=W<=4*y*p):
            raise ArithmeticError("Quarter wave outside thickness box")
        if pi/2*max(W-4*p*x,4*q*y-W)/W + 2*pi*k*y/W > delta:
            raise ArithmeticError("Phase envelope")
    # |cos(phase)| <= c, 1-e <= |sin(phase)| <= s by the power series.
    e = delta**2/(1-delta**2)
    c,s = delta/(1-delta**2),1+e
    def layer(bounds):
        p,q,k,t = bounds
        scale = 4*pi*q*k*(t+F(1,2))/W
        return p,q+k,scale
    p,q,wh = layer(h)
    u,v,wl = layer(l)
    aa,bb = c*c+v*s*s/p,c*s*(1/u+1/p)
    cc,dd = c*s*(q+v),c*c+q*s*s/u
    minimum = p*(1-e)**2/v-c*c
    energy = F(0)
    field = F(1)
    for _ in N:
        # Upper bound |E(z)| anywhere in a layer from the exit face.
        energy += wl*((field+hi/u)/(1-delta))**2
        edge_e,edge_h = c*field+s*hi/u,v*s*field+c*hi
        energy += wh*((edge_e+edge_h/p)/(1-delta))**2
        field,lo,hi = aa*field+bb*hi,minimum*lo-cc*field,cc*field+dd*hi
        if lo<=field:
            raise ArithmeticError("Vacant lower bound")
        tmin,tmax = 4/(hi+field)**2,4/(lo-field)**2
        lower,upper = F("3.445")*tmin,F("3.455")*tmax
        yield 1-upper-energy*tmax,1-lower,lower,upper



def optimum(grid):
    r,t,_ = grid[:,:3].T
    def closest(row):
        return int(np.argmin(row)+1) if np.any(np.isfinite(row)) else None
    distance = abs(r-.994)
    etm,itm = grid[11,:3],grid[7,:3]
    return dict(end=closest(np.where(t<=5e-6,5e-6-t,np.inf)),input=closest(distance),
                later=closest(np.where((r>.994)&(t<.004),distance,np.inf)),
                end_checks=(abs(etm-[.99998,4e-6,16e-6])<=[5e-6,.5e-6,.5e-6]).tolist(),
                input_checks=[bool(itm[0]>.994 and itm[1]<.004),bool(abs(itm[2]-16e-6)<=.5e-6)])


def prove(bounds,strict):
    x = F(".9935")
    y = F(".9945")
    a,b = bounds[7][:2]
    def distance(r,s):
        return max(abs(r-y),abs(s-x))
    def valid(i,j,l,t):
        return not strict or (i>F(".994") and t<F(".004"))
    return [j+1 for j,z in enumerate(bounds)
            if valid(*z) and distance(*z[:2])<max(0,a-y,x-b)]


def audit():
    spec = json.loads(checked(DOC/"mirror-mat01-plan.json",PLAN))
    checked(Path(periodic.__file__),spec["periodic"])
    bounds = list(enclosure())
    cases = []
    worst = np.zeros(8)
    for rounded in (False,True):
        series = []
        for variant in range(4):
            values = []
            for j in N:
                data,errors = score(*stack(j,rounded,variant),not rounded)
                worst[:len(errors)] = np.maximum(worst[:len(errors)],errors)
                values.append(data)
            series.append(np.array(values))
        for j,(a,b,c,d) in enumerate(bounds):
            r,t = series[0][j,:2]
            if not float(a)<=r<=float(b) or not float(c)<=t<=float(d):
                raise ArithmeticError("Enclosure violation")
        for i in (0,1):
            np.testing.assert_allclose(series[i][:,1],series[3-i][:,1],atol=1e-10,rtol=0)
        cases.append(dict(rule=[optimum(v) for v in series],primary=series[0].tolist(),
                          controls=[v[[7,11]].tolist() for v in series[1:]]))
    if not np.all(worst<=1e-10):
        raise ArithmeticError(worst)
    def outward(x,upper):
        return -((-x*10**12)//1) if upper else (x*10**12)//1
    return dict(plan=PLAN,code=sha256(Path(__file__).read_bytes()).hexdigest(),numpy=np.__version__,
                residuals=worst.tolist(),cases=cases,witnesses=[prove(bounds,v) for v in (False,True)],
                bounds=[[outward(x,i%2) for i,x in enumerate(z)] for z in bounds])


if __name__=="__main__":
    raw = json.dumps(audit(),separators=(",",":"),allow_nan=False)
    with Path(sys.argv[1]).open("xb") as out:
        out.write(gzip.compress(raw.encode(),mtime=0))
