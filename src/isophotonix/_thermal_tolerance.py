"""Worst normal-incidence transmittance of one passive layer over a thickness interval."""
from cmath import exp as phase
from heapq import heappop, heappush
from math import exp, isfinite, pi, ulp

WIDTH = 1.e-7


def minimum_transmission(wave, n, k, incident, substrate, low, high):
    """Return numerical bounds, and a physical thickness witnessing the upper one.

    All lengths use the same unit. With N = n+ik, put p = r01 r12 and let C be
    the single-pass power prefactor. The usual Airy transmission is C/D(d), with

        D(d) = exp(b d) + |p|² exp(-b d) + 2 Re[p exp(i a d)].

    The nonoscillating part increases with d because |p| <= 1 and b >= 0.
    A maximum therefore occurs within the last oscillation, even for a very
    wide interval. Bound D above using linear interpolation plus |D''| h²/8
    on each subinterval of width h. Scale C and D by exp(-b high) throughout.
    """
    if (not all(isfinite(v) for v in (wave,n,k,incident,substrate,low,high))
            or min(wave,n,incident,substrate)<=0 or k<0 or not 0<=low<=high):
        raise ValueError("Require passive optical constants and ordered thickness bounds.")
    index = complex(n,k)
    p = (incident-index)*(index-substrate)/((incident+index)*(index+substrate))
    a,b = 4*pi*n/wave,4*pi*k/wave
    attenuation = exp(-b*high)
    scale = abs(4*incident*index/((incident+index)*(index+substrate)))**2
    scale *= substrate/incident*attenuation
    curvature = b*b*(1+abs(p)**2*attenuation)+2*a*a*abs(p)*attenuation
    guard = 64*(ulp(1.)+abs(p)*attenuation*ulp(a*high))

    def denominator(d):
        # Keep both exponentials bounded in a strongly attenuating layer.
        return abs(exp(-b*(high-d)/2)+p*exp(-b*(high+d)/2)*phase(1j*a*d))**2

    def enqueue(x,y,u,v):
        ceiling = max(u,v)+curvature*(y-x)**2/8
        heappush(queue,(-ceiling,x,y,u,v))

    start = max(low,high-2*pi/a)
    left,right = denominator(start),denominator(high)
    best,thickness = max((left,start),(right,high))
    queue = []
    enqueue(start,high,left,right)
    for _ in range(4096):
        neg,x,y,u,v = heappop(queue)
        lower = max(0., scale/(-neg+guard)-1e-12)
        upper = min(1., scale/(best-guard)+1e-12) if best>guard else 1.
        if 0<=upper-lower<=WIDTH and best>0:
            return dict(lower=lower,upper=upper,witness_um=thickness,transmission=scale/best)
        middle = (x+y)/2
        if not x<middle<y:
            break
        value = denominator(middle)
        if value>best:
            best,thickness = value,middle
        enqueue(x,middle,u,value)
        enqueue(middle,y,value,v)
    raise ArithmeticError("Could not bound transmission to 1e-7. Check the optical inputs.")
