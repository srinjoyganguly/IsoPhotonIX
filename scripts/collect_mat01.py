"""Integrate angular power from the coherent relayed spectrum, including its phase."""
from itertools import product

import numpy as np
from scripts import pupil_mat01 as p

RADII = (.1,.25,.45)
WAISTS = (.5,1.,2.,4.)
ORDERS = np.array([np.ones(len(p.J)),p.J!=0,p.J==1])
DETECTORS = list(product(WAISTS,RADII))
SHIFT = np.arange(4)/4


def pupil(radius, cartesian):
    """Quadrature on a disk around the positive first order."""
    if cartesian:
        a,b = np.polynomial.legendre.leggauss(76)
        t = np.pi/2*a
        c = np.cos(t)
        x = np.broadcast_to(1+radius*np.sin(t)[:,None], (len(a),len(a)))
        y = radius*c[:,None]*a
        weight = np.outer(c*c*b,b)*np.pi/2*radius**2
    else:
        a,b = np.polynomial.legendre.leggauss(64)
        r = radius*(1+a)/2
        t = 2*np.pi*np.arange(120)/120
        x = 1+np.outer(r,np.cos(t))
        y = np.outer(r,np.sin(t))
        weight = np.broadcast_to((r*b*radius*np.pi/120)[:,None],x.shape)
    return x.ravel(),y.ravel(),weight.ravel()


def kernel(waist,radius,cartesian=False):
    """Return two Hermitian forms, Maxwell Z flux and scalar paraxial power."""
    x,y,weight = pupil(radius,cartesian)
    u,v = p.w.Q*x,p.w.Q*y
    z = np.sqrt(1-u*u-v*v)
    if cartesian:
        electric = np.column_stack((np.zeros(len(u)),np.ones(len(u)),-v/z))
        magnetic = np.cross(np.column_stack((u,v,z)),electric)
        admittance = np.cross(electric,magnetic)[:,2]
    else:
        admittance = (1-u*u)/z
    envelope = np.exp(-(np.pi*waist)**2*((x[:,None]-p.J)**2+y[:,None]**2))
    weight *= 2*np.pi*waist**2
    return np.array([(envelope.T*w)@envelope for w in (weight*admittance,weight)])


def scalar(waist,radius):
    """Product of Gaussian beams integrated by noncentral chi-square probability."""
    from scipy.stats import ncx2
    scale = np.pi*waist
    a,b = p.J[:,None],p.J[None,:]
    probability = ncx2.cdf((2*scale*radius)**2,2,(scale*(a+b-2))**2)
    return probability*np.exp(-.5*scale**2*(a-b)**2)


def forms():
    measured,errors = [],[]
    for waist,radius in DETECTORS:
        polar = kernel(waist,radius)
        cart = kernel(waist,radius,True)
        errors.append([abs(polar-cart).max(),abs(polar[1]-scalar(waist,radius)).max()])
        measured.append([*polar,cart[0]])
    # E_j gains phase exp(+2 pi i j x0 / period) up to a common angular factor.
    d = np.exp(2j*np.pi*np.outer(SHIFT,p.J))[:,None,:]*ORDERS
    angular = np.swapaxes(measured,0,1)
    result = angular[:,:,None,None,:,:]*(d[...,None]*d[...,None,:].conj())
    return result.reshape(3,len(DETECTORS)*len(SHIFT),3,len(p.J),len(p.J)),np.array(errors)


def time_weights(n,quadrature=False):
    """Mean weights of |left|², Re(left*right) and |right|² on each contrast cell."""
    prev = p.prev
    tau = p.g.tau(np.array(prev.K))[:,None,None]
    start,end = prev.START[:,None],(prev.START+prev.WIDTH)[:,None]
    index = np.arange(n)
    lo = np.maximum(index/n,np.exp(-end/tau))
    hi = np.minimum((index+1)/n,np.exp(-start/tau))
    step = np.maximum(hi-lo,0.)
    scale = tau/prev.WIDTH[:,None]
    if quadrature:
        # Integrate the two endpoint field interpolation weights directly in time.
        x,w = np.polynomial.legendre.leggauss(16)
        points = np.log(lo)[...,None]+np.log1p(step/lo)[...,None]*(1+x)/2
        r = n*np.exp(points)-index[:,None]
        kernel = np.stack(((1-r)**2,2*r*(1-r),r*r),axis=-2)
        weights = (kernel@w)*np.log1p(step/lo)[...,None]/2
    else:
        m0 = np.log1p(step/lo)
        m1 = n*step-index*m0
        m2 = n**2*step*(lo+.5*step)-2*n*index*step+index**2*m0
        weights = np.stack((m0-2*m1+m2,2*(m1-m2),m2),axis=-1)
    weights = weights*scale[...,None]
    np.testing.assert_allclose(weights.sum(axis=(-1,-2)),1.,rtol=0,atol=1e-12)
    return weights


def power(coupling,fields):
    """For each aperture and channel use the full time-averaged coherence matrix."""
    left,right = fields[:-1],fields[1:]
    def cross(a,b):
        return a[...,None]*b[:,None,:].conj()
    terms = np.stack((cross(left,left),.5*(cross(left,right)+cross(right,left)),cross(right,right)),axis=1)
    weights = np.stack([time_weights(len(left),q) for q in (False,True)])
    coherence = weights.reshape(-1,3*len(left))@terms.reshape(3*len(left),-1)
    flat = coupling.reshape(-1,coherence.shape[1])
    values = (flat@coherence.T).reshape(*coupling.shape[:-2],*weights.shape[:3])
    if not np.isfinite(values).all() or abs(values.imag).max()>1e-12 or np.min(values.real)<-1e-12:
        raise ArithmeticError("Invalid collected power")
    return values.real


def profiles(values,observations):
    wave = values[...,None,:10]-values[...,10:,None]
    denom = wave[...,:1]
    valid = np.all(denom>0,axis=(-2,-1))
    # Invalid denominators stay in the failure mask. Their quotient is undefined.
    result = np.divide(wave[...,1:],denom,where=denom>0,out=np.full_like(wave[...,1:],np.nan))
    error = np.max(abs(result[...,None,:,:]-observations),axis=(-3,-2,-1),
                   where=np.isfinite(observations),initial=0.)
    return result,valid,error
