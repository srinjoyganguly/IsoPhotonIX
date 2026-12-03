"""Scalar TE finite differences in frequency, with discrete outgoing half spaces and unit incident Ey."""
import math
import time
import numpy as np
from .fdfd_geometry import native_cell

RESIDUAL_LIMIT=1.e-8
FLUX_LIMIT=1.e-8


class UnresolvedChannel(ValueError):
    """The discrete and continuum channels cannot share an unambiguous propagation classification."""


def material_grid(spec):
    geometry=spec.layout();nz,nx=geometry['grid_shape'];dz,dx=geometry['cell_pitch_um']
    edges=np.linspace(-spec.period_um/2,spec.period_um/2,nx+1)
    x=(edges[:-1]+edges[1:])/2;z=(np.arange(nz)+.5)*dz
    depth_edges=np.arange(nz+1)*dz
    epsilon=np.zeros((nz,nx))
    front=0.
    for layer in spec.layers:
        rear=front+layer.thickness_um
        depth_fraction=np.maximum(0.,np.minimum(depth_edges[1:],rear)-np.maximum(depth_edges[:-1],front))/dz
        active = layer.active_indices()
        if len(active) == 1:
            stripe = np.full(nx, active[0]**2)
        else:
            center=layer.centre_fraction*spec.period_um;half=layer.fill*spec.period_um/2
            cover=np.zeros(nx)
            for shift in (-spec.period_um,0.,spec.period_um):
                cover+=np.maximum(0.,np.minimum(edges[1:],center+shift+half)-np.maximum(edges[:-1],center+shift-half))/dx
            stripe=layer.groove_index**2+np.clip(cover,0.,1.)*(layer.ridge_index**2-layer.groove_index**2)
        epsilon+=depth_fraction[:,None]*stripe[None,:]
        front=rear
    return x,z,epsilon


def radiation(index,k0,kx,dx,dz):
    """Eigenvalues of a single outward step for the centered Helmholtz difference operator."""
    continuum=(k0*index)**2-kx**2
    discrete=(k0*index)**2-(2*np.sin(kx*dx/2)/dx)**2
    scale=(k0*index)**2
    if np.any(abs(continuum)<=1.e-11*scale) or np.any(abs(discrete)<=1.e-11*scale):
        raise UnresolvedChannel('An exterior diffraction order is at grazing cutoff.')
    if np.any((continuum>0)!=(discrete>0)):
        raise UnresolvedChannel('The mesh and continuum disagree about a propagating order. Refine the grid.')
    if np.any(discrete*dz**2>=4.):
        raise UnresolvedChannel('A propagating axial wave is under-resolved on the difference grid.')
    # The inverse hyperbolic sine form retains precision for small wavenumbers.
    theta=np.empty(len(kx),complex);prop=discrete>0
    theta[prop]=2*np.arcsin(.5*dz*np.sqrt(discrete[prop]))
    theta[~prop]=2j*np.arcsinh(.5*dz*np.sqrt(-discrete[~prop]))
    return theta,prop


def channel_basis(spec,wavelength,x):
    nz,nx=spec.layout()['grid_shape'];dz,dx=spec.layout()['cell_pitch_um']
    orders=np.arange(-(nx//2),nx-nx//2,dtype=np.int32)
    k0=2*np.pi/wavelength
    beta=k0*spec.top_index*math.sin(math.radians(spec.incidence_deg))
    kx=beta+2*np.pi*orders/spec.period_um
    transform=np.exp(1j*x[:,None]*kx[None,:])/math.sqrt(nx)
    front,front_prop=radiation(spec.top_index,k0,kx,dx,dz)
    rear,rear_prop=radiation(spec.bottom_index,k0,kx,dx,dz)
    return {'orders':orders,'incident':nx//2,'beta':beta,'matrix':transform,'front':front,'rear':rear,
            'front_prop':front_prop,'rear_prop':rear_prop}


def system(spec,wavelength,epsilon,x):
    import scipy.sparse as sp
    nz,nx=epsilon.shape;dz,dx=spec.layout()['cell_pitch_um']
    modes=channel_basis(spec,wavelength,x)
    q=modes['matrix'];twist=np.exp(1j*modes['beta']*spec.period_um)
    lateral=sp.diags([np.ones(nx-1),-2*np.ones(nx),np.ones(nx-1)],[-1,0,1],format='lil',dtype=complex)
    lateral[0,-1]=twist.conjugate();lateral[-1,0]=twist
    depth=sp.diags([np.ones(nz+1),-2*np.ones(nz+2),np.ones(nz+1)],[-1,0,1],format='csr')
    # Scale all rows by dz². Rows 0 and nz+1 are homogeneous cell centers outside the physical interfaces.
    interior=np.vstack([np.full(nx,spec.top_index**2),epsilon,np.full(nx,spec.bottom_index**2)])
    mass=sp.diags(((2*np.pi/wavelength*dz)**2*interior).ravel(),format='csr')
    mat=(sp.kron(sp.eye(nz+2),lateral.tocsr(),format='csr')*(dz/dx)**2+
         sp.kron(depth,sp.eye(nx),format='csr')+mass)
    top=(q*np.exp(1j*modes['front']))@q.conj().T
    bottom=(q*np.exp(1j*modes['rear']))@q.conj().T
    mat+=sp.block_diag((sp.csr_matrix(top),sp.csr_matrix((nz*nx,nz*nx)),sp.csr_matrix(bottom)),format='csr')
    c=modes['incident'];theta=modes['front'][c]
    a=np.exp(1j*modes['beta']*x-.5j*theta)
    rhs=np.zeros(nx*(nz+2),complex)
    rhs[:nx]=a*(np.exp(1j*theta)-np.exp(-1j*theta))
    return mat,rhs,modes


def exterior(fields,modes):
    nx=fields.shape[1];q=modes['matrix']
    top=q.conj().T@fields[0]/math.sqrt(nx)
    bottom=q.conj().T@fields[-1]/math.sqrt(nx)
    c=modes['incident']
    top[c]-=np.exp(-.5j*modes['front'][c])
    r=top*np.exp(-.5j*modes['front']);t=bottom*np.exp(-.5j*modes['rear'])
    factor=np.sin(modes['front'][c].real)
    def normal_power(coef,theta,prop):
        return np.where(prop,np.sin(theta.real)/factor*abs(coef)**2,0.)
    return r,t,normal_power(r,modes['front'],modes['front_prop']),normal_power(t,modes['rear'],modes['rear_prop'])


def solve_periodic(config):
    """Return native grid fields, face orders and per-wavelength numerical diagnostics."""
    from scipy.sparse.linalg import spsolve
    spec=native_cell(config);x,z,eps=material_grid(spec)
    started=time.perf_counter();nz,nx=eps.shape;ns=len(spec.wavelength_um)
    orders=np.arange(-(nx//2),nx-nx//2,dtype=np.int32)
    waves=np.asarray(spec.wavelength_um)
    arrays={'x_um':x,'depth_um':z,'epsilon':eps,'wavelength_um':waves,'orders':orders,
            'valid_bin':np.zeros(ns,bool),'grid_field':np.full((ns,nz+2,nx),complex(np.nan,np.nan)),
            'r':np.full((ns,nx),complex(np.nan,np.nan)),'t':np.full((ns,nx),complex(np.nan,np.nan)),
            'power_r':np.full((ns,nx),np.nan),'power_t':np.full((ns,nx),np.nan)}
    diagnostics={'relative_residual':[],'flux_imbalance':[],'reasons':[]}
    for j,wl in enumerate(waves):
        residual=closure=None;reason=None
        try:
            mat,rhs,modes=system(spec,wl,eps,x)
        except UnresolvedChannel as exc:
            reason=str(exc)
        else:
            solution=spsolve(mat.tocsc(),rhs,permc_spec='COLAMD')
            if not np.isfinite(solution).all():
                raise ValueError('The sparse Helmholtz solve returned a nonfinite native field.')
            residual=float(np.linalg.norm(mat@solution-rhs)/np.linalg.norm(rhs))
            field=solution.reshape(nz+2,nx)
            r,t,pr,pt=exterior(field,modes)
            closure=float(abs(1.-np.sum(pr+pt)))
            arrays['grid_field'][j]=field
            if residual<=RESIDUAL_LIMIT and closure<=FLUX_LIMIT:
                for key,v in zip(('r','t','power_r','power_t'),(r,t,pr,pt),strict=True):
                    arrays[key][j]=v
                arrays['valid_bin'][j]=True
            else:
                reason='The measured field failed the discrete residual or outgoing flux criterion.'
        diagnostics['relative_residual'].append(residual);diagnostics['flux_imbalance'].append(closure)
        diagnostics['reasons'].append(reason)
    diagnostics['total_seconds']=time.perf_counter()-started
    return arrays,diagnostics
