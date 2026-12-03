"""Independent normal-incidence Jones solution for a transparent uniaxial slab in vacuum."""
import math
import numpy as np


def slab_jones(ordinary,extraordinary,polar_deg,azimuth_deg,thickness_um,wavelength_um):
    """Fields at the physical front/rear faces in the fixed laboratory Ex/Ey basis.

    Continuity of normal D sets Dz=0. The projected extraordinary field sees an
    effective transverse index. The ordinary and extraordinary transverse axes
    each undergo their own multiple-reflection Fabry–Perot interference.
    """
    theta,phi=map(math.radians,(polar_deg,azimuth_deg))
    n_e=ordinary*extraordinary/math.sqrt(ordinary**2*math.sin(theta)**2+extraordinary**2*math.cos(theta)**2)
    u=np.array([math.cos(phi),math.sin(phi)])
    eproj=np.outer(u,u)
    oproj=np.eye(2)-eproj
    def eigenchannel(n):
        rho=(1-n)/(1+n)
        p=np.exp(2j*np.pi*n*thickness_um/np.asarray(wavelength_um))
        return rho*(1-p*p)/(1-rho*rho*p*p), (1-rho*rho)*p/(1-rho*rho*p*p)
    re,te=eigenchannel(n_e)
    ro,to=eigenchannel(ordinary)
    return (re[...,None,None]*eproj+ro[...,None,None]*oproj,
            te[...,None,None]*eproj+to[...,None,None]*oproj)


def schur_indices(epsilon):
    """Independent eigenproblem implied by the three-dimensional constitutive tensor at normal incidence."""
    epsilon=np.asarray(epsilon,dtype=float)
    schur=epsilon[:2,:2]-np.outer(epsilon[:2,2],epsilon[2,:2])/epsilon[2,2]
    return np.sqrt(np.linalg.eigvalsh(schur))
