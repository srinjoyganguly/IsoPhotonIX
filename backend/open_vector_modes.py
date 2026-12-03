"""Transverse staggered-grid full-vector Maxwell modes of reciprocal isotropic rectangular guides.

Propagation is along x with exp(i beta x - i omega t). Transverse y,z are periodic
at the outer numerical edges. Optional complex coordinate stretches attenuate
outgoing fields before they reach those edges.
"""
import numpy as np


def _axis(span, count, pml):
    from scipy.sparse import coo_matrix, diags, eye
    step=span/count
    nodes=(np.arange(count)/count-.5)*span
    half=nodes+step/2
    wrap=coo_matrix((np.ones(count),(np.arange(count),(np.arange(count)+1)%count)),shape=(count,count)).tocsr()
    forward=(wrap-eye(count,format='csr'))/step
    backward=-forward.T
    def stretch(coords):
        if not pml:return np.ones(count)
        depth=np.clip((np.abs(coords)-(span/2-pml))/pml,0.,1.)
        return 1+3j*depth**3
    return nodes,half,diags(1/stretch(half))@forward,diags(1/stretch(nodes))@backward


def _fraction(axis,center,width,step):
    if width is None:return np.ones(len(axis))
    return np.clip((np.minimum(axis+step/2,center+width/2)-np.maximum(axis-step/2,center-width/2))/step,0,1)


def _permittivity(y,z,dy,dz,section,background,normal):
    cy,cz=section.get('center_um',[0.,0.]);width,height=section['size_um']
    ny=_fraction(y,cy,width,dy)[:,None];nz=_fraction(z,cz,height,dz)[None,:]
    core=complex(*section['index'])**2
    if normal==1:return background+nz*(1/(ny/core+(1-ny)/background)-background)
    if normal==2:return background+ny*(1/(nz/core+(1-nz)/background)-background)
    return background+(core-background)*ny*nz


def solve_vector_section(section,*,span_um,grid,wavelength_um,background_index,pml_um,guess_index,mode_count):
    """Return all requested local vector eigenpairs nearest a declared real index shift."""
    from scipy.sparse import bmat,diags,eye,kron
    from scipy.sparse.linalg import eigs
    ly,lz=span_um;ny,nz=grid;dy,dz=ly/ny,lz/nz
    if not (12<=ny<=300 and 12<=nz<=300 and ny*nz<=24_000 and 1<=mode_count<=32 and ny*nz*mode_count<=400_000):
        raise ValueError('Use 12–300 cells per transverse axis, at most 24000 sites and 1–32 modes within 400000 mode-sites.')
    width,height=section['size_um'];cy,cz=section.get('center_um',[0.,0.])
    if any(v is not None and (v<=0 or abs(center)+v/2>span/2-pml_um+1e-12)
           for v,center,span in [(width,cy,ly),(height,cz,lz)]):
        raise ValueError('Keep the finite physical core outside the absorbing layers.')
    if not (0<=pml_um<min(span_um)/2 and (pml_um==0 or pml_um>=3*max(dy,dz))):
        raise ValueError('Resolve each open-boundary layer with at least three cells.')
    if (not np.isfinite([*span_um,wavelength_um,*background_index,*section['index'],guess_index]).all() or
            min(*span_um,wavelength_um,background_index[0],section['index'][0],guess_index)<=0 or
            min(background_index[1],section['index'][1])<0):
        raise ValueError('Use finite passive indices, positive sizes, wavelength and index shift.')
    yn,yh,yf,yb=_axis(ly,ny,pml_um);zn,zh,zf,zb=_axis(lz,nz,pml_um)
    I=eye(ny*nz,format='csr')
    yf,yb=kron(yf,eye(nz),format='csr'),kron(yb,eye(nz),format='csr')
    zf,zb=kron(eye(ny),zf,format='csr'),kron(eye(ny),zb,format='csr')
    bg=complex(*background_index)**2
    ex,ey,ez=[_permittivity(y,z,dy,dz,section,bg,n) for y,z,n in [(yn,zn,0),(yh,zn,1),(yn,zh,2)]]
    k0=2*np.pi/wavelength_um;inv=diags(1/ex.ravel())/k0
    # A maps (Hy,Hz) to beta*(Ey,Ez); B maps (Ey,Ez) to beta*(Hy,Hz).
    A=bmat([[-yf@inv@zb,k0*I+yf@inv@yb],[-k0*I-zf@inv@zb,zf@inv@yb]],format='csr')
    B=bmat([[yb@zf/k0,-k0*diags(ez.ravel())-yb@yf/k0],
            [k0*diags(ey.ravel())+zb@zf/k0,-zb@yf/k0]],format='csr')
    op=(A@B).tocsc()
    if not pml_um and not np.any(op.data.imag):op=op.real
    seed=np.random.default_rng(2603).standard_normal(op.shape[0])
    vals,vectors=eigs(op,k=mode_count,sigma=(k0*guess_index)**2,v0=seed,tol=1e-10,maxiter=1800)
    ix=np.argsort(np.sqrt(vals.astype(complex)).real)[::-1]
    N=ny*nz
    result=[]
    for j in ix:
        beta=np.sqrt(complex(vals[j]));eflat=vectors[:,j].astype(complex);hflat=B@eflat/beta
        residual=float(np.linalg.norm(op@eflat-vals[j]*eflat)/(abs(vals[j])*np.linalg.norm(eflat)))
        et1,et2=eflat[:N],eflat[N:];ht1,ht2=hflat[:N],hflat[N:]
        el=(1j/k0)*(yb@ht2-zb@ht1)/ex.ravel()
        hl=(-1j/k0)*(yf@et2-zf@et1)
        power=float(.5*dy*dz*np.sum((et1*ht2.conj()-et2*ht1.conj()).real))
        if not np.isfinite(power) or power<=1e-14:raise ValueError('A selected mode lacks resolvable forward power.')
        anchor=eflat[int(np.argmax(np.abs(eflat)))]
        factor=np.exp(-1j*np.angle(anchor))/np.sqrt(power)
        E=np.stack([el,et1,et2]).reshape(3,ny,nz)*factor
        H=np.stack([hl,ht1,ht2]).reshape(3,ny,nz)*factor
        intensity=np.abs(E)**2
        masks=[((np.abs(y[:,None])>=ly/2-pml_um)|(np.abs(z[None,:])>=lz/2-pml_um)) if pml_um else np.zeros((ny,nz),bool)
               for y,z in [(yn,zn),(yh,zn),(yn,zh)]]
        tail=float(sum(a[m].sum() for a,m in zip(intensity,masks))/intensity.sum())
        result.append(dict(beta=beta,n_eff=beta/k0,E=E,H=H,residual=residual,pml_fraction=tail,
                           eps=np.stack([ex,ey,ez]),dA=dy*dz,transverse_Ez_fraction=float(intensity[2].sum()/intensity[1:].sum())))
    return result
