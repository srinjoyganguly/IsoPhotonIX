"""Direct longitudinal E recovery from the signed transverse electric flux.

For Ex = i*a and propagation exp(i*beta*x), discrete div D=0 gives
beta*Mx*a = net transverse dielectric flux through each dual cell. This
removes two differentiated terms that cancel algebraically in the original
inverse-curl recovery. No change in the transverse eigenvectors or beta.
"""
from pathlib import Path

import numpy as np
from scripts import circuit01 as solver

PLAN = solver.PLAN.with_name("circuit01-gauss.txt")
PIN = "e778c9bf7fde9edfbb105c8bb018477d2db53f8c415a35fd4c77b662dc05f746"


def reconstruct(y,z,eps,e,beta):
    if (not np.isfinite(e).all() or not np.isfinite(beta) or beta<=0 or
            eps.shape!=(len(y)-1,len(z)-1) or np.any(eps<=0)):
        raise ValueError("Invalid guide data")
    m,n = eps.shape
    start = (m-1)*(n-1)
    mid = start+m*(n-1)
    dy,dz = np.diff(y)[:,None],np.diff(z)
    a,u,v = solver.rail.volumes(eps*dy*dz)
    horizontal = np.diff(u*e[start:mid].reshape(u.shape)/dy,axis=0)
    vertical = np.diff(v*e[mid:].reshape(v.shape)/dz,axis=1)
    x = ((horizontal+vertical)/(beta*a)).ravel()
    # Independently form the mass-weighted divergence from the original curl
    # blocks. In the unscaled stencil the axial coupling is an orthogonal
    # signed permutation J. Its inverse is exactly J transposed.
    curl,mass,_ = solver.rail.operator(y,z,eps,1/(2*np.pi))
    b,j = curl[m*n:,:start],curl[m*n:,start:]
    check = b.T@(j@(mass[start:]*e[start:]))/(beta*mass[:start])
    result = np.r_[x,e[start:]]
    norm = np.linalg.norm(result)
    if not np.isfinite(norm) or norm<=0:
        raise ValueError("Invalid field")
    return result,float(np.linalg.norm(x-check)/norm),float(np.linalg.norm(x-e[:start])/norm)
