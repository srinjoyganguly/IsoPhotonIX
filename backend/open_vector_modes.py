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


def _uniform_eigenpairs(ny,nz,dy,dz,epsilon,k0,guess,count):
    """Complete repeated spatial harmonics analytically on the actual periodic Yee grid."""
    ky=2*np.pi*np.fft.fftfreq(ny,dy);kz=2*np.pi*np.fft.fftfreq(nz,dz)
    sy=2*np.sin(ky*dy/2)/dy;sz=2*np.sin(kz*dz/2)/dz
    eigen=epsilon*k0**2-sy[:,None]**2-sz[None,:]**2
    ordered=np.argsort(abs(eigen-(k0*guess)**2),axis=None,kind='stable')
    values=[];vectors=[]
    yy=np.arange(ny)[:,None]*dy;zz=np.arange(nz)[None,:]*dz
    for flat in ordered[:(count+1)//2]:
        i,j=np.unravel_index(flat,(ny,nz));magnitude=np.hypot(sy[i],sz[j])
        pol=[(1.,0.),(0.,1.)] if magnitude==0 else [(-sz[j]/magnitude,sy[i]/magnitude),(sy[i]/magnitude,sz[j]/magnitude)]
        for y,z in pol:
            phase=ky[i]*yy+kz[j]*zz
            vectors.append(np.r_[(y*np.exp(1j*(phase+ky[i]*dy/2))).ravel(),(z*np.exp(1j*(phase+kz[j]*dz/2))).ravel()])
            values.append(eigen[i,j])
            if len(values)==count:break
    return np.asarray(values),np.column_stack(vectors)


def _mirror_embedding(ny,nz,sector):
    """Orthonormal reflection orbits for (Ey, Ez) on their own staggered native sites."""
    from scipy.sparse import block_diag,coo_matrix,kron
    choices={"even-even":(1,1),"even-odd":(1,-1),"odd-even":(-1,1),"odd-odd":(-1,-1)}
    if sector not in choices:
        raise ValueError("Select even or odd transverse mirror parity independently in y and z.")
    sy,sz=choices[sector]
    def axis(count,half,sign):
        n=np.arange(count)
        reflected=(-n-half)%count
        first=n[(n<reflected)|((n==reflected)&(sign==1))]
        other=reflected[first]
        paired=other!=first
        column=np.arange(len(first))
        weights=np.where(paired,1/np.sqrt(2),1.)
        return coo_matrix((np.r_[weights,sign*weights[paired]],
                           (np.r_[first,other[paired]],np.r_[column,column[paired]])),
                          shape=(count,len(first))).tocsr()
    # Tangential electric fields change sign only across the mirror normal to their component.
    ey=kron(axis(ny,1,-sy),axis(nz,0,sz),format="csr")
    ez=kron(axis(ny,0,sy),axis(nz,1,-sz),format="csr")
    return block_diag((ey,ez),format="csr")


def solve_vector_section(section,*,span_um,grid,wavelength_um,background_index,pml_um,guess_index,mode_count,allow_reactive=False,closed_complex_pairs=False,single_mode_refinement=False,mirror_sector=None):
    """Return all requested local vector eigenpairs nearest a declared real index shift."""
    from scipy.sparse import bmat,diags,eye,kron
    from scipy.sparse.linalg import eigs
    ly,lz=span_um;ny,nz=grid;dy,dz=ly/ny,lz/nz
    if closed_complex_pairs and (not allow_reactive or pml_um or background_index[1] or section['index'][1]):
        raise ValueError('Complex auxiliary pairs require the lossless real periodic operator.')
    limit,work=(64,700_000) if allow_reactive else (32,400_000)
    if single_mode_refinement and (mode_count != 1 or allow_reactive or closed_complex_pairs):
        raise ValueError('Extended transverse refinement supports one directly excited mode.')
    # Native research acquisition explicitly opts into larger single-mode matrices.
    # Studio and existing solver callers keep their regular memory admission limit.
    site_limit = 57_600 if single_mode_refinement else 24_000
    if not (12<=ny<=300 and 12<=nz<=300 and ny*nz<=site_limit and 1<=mode_count<=limit and ny*nz*mode_count<=work):
        raise ValueError(f'Use 12–300 cells per transverse axis, at most {site_limit} sites, and a mode count within the local budget.')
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
    sector_control=None
    if mirror_sector is not None:
        if max(abs(cy),abs(cz))>1e-12:
            raise ValueError("A transverse mirror sector requires a core centered in both y and z.")
        embedding=_mirror_embedding(ny,nz,mirror_sector)
        acted=op@embedding
        reduced=(embedding.T@acted).tocsc()
        invariant=np.linalg.norm((acted-embedding@reduced).data)/np.linalg.norm(acted.data)
        if invariant>1e-10 or mode_count>=reduced.shape[0]-1:
            raise ValueError("The original Maxwell operator does not resolve this mirror sector or requested mode count.")
        seed=np.random.default_rng(2603).standard_normal(reduced.shape[0])
        vals,restricted=eigs(reduced,k=mode_count,sigma=(k0*guess_index)**2,v0=seed,tol=1e-10,maxiter=1800)
        vectors=embedding@restricted
        sector_control=dict(sector=mirror_sector,full_unknowns=op.shape[0],solved_unknowns=reduced.shape[0],
                            full_operator_invariance_error=float(invariant))
    elif not pml_um and np.all(ex==ex.flat[0]) and np.all(ey==ex.flat[0]) and np.all(ez==ex.flat[0]):
        vals,vectors=_uniform_eigenpairs(ny,nz,dy,dz,ex.flat[0],k0,guess_index,mode_count)
    else:
        seed=np.random.default_rng(2603).standard_normal(op.shape[0])
        vals,vectors=eigs(op,k=mode_count,sigma=(k0*guess_index)**2,v0=seed,tol=1e-10,maxiter=1800)
    # Deterministic descending propagation eigenvalue order, then decreasing evanescent decay length.
    ix=np.lexsort((np.abs(np.sqrt(vals.astype(complex)).imag),-np.where(vals.real>0,np.sqrt(np.maximum(vals.real,0)),0.)))
    N=ny*nz
    result=[]
    for j in ix:
        beta=np.sqrt(complex(vals[j]))
        reactive=bool(allow_reactive and np.isrealobj(op.data) and vals[j].real<0 and abs(vals[j].imag)<=1e-8*abs(vals[j]))
        complex_pair=bool(closed_complex_pairs and np.isrealobj(op.data) and abs(beta.imag)>1e-6*k0 and not reactive)
        if reactive:beta=1j*np.sqrt(-vals[j].real)
        elif complex_pair and beta.imag<0:beta=-beta
        if abs(beta)<1e-8*k0:raise ValueError('A near-cutoff auxiliary mode has unresolved characteristic impedance.')
        eflat=vectors[:,j].astype(complex);hflat=B@eflat/beta
        residual=float(np.linalg.norm(op@eflat-vals[j]*eflat)/(abs(vals[j])*np.linalg.norm(eflat)))
        et1,et2=eflat[:N],eflat[N:];ht1,ht2=hflat[:N],hflat[N:]
        el=(1j/k0)*(yb@ht2-zb@ht1)/ex.ravel()
        hl=(-1j/k0)*(yf@et2-zf@et1)
        complex_flux=.5*dy*dz*np.sum(et1*ht2.conj()-et2*ht1.conj())
        power=abs(complex_flux.imag) if reactive else complex_flux.real
        if complex_pair:
            energy=.25*dy*dz*(np.sum(abs(eflat)**2)+np.sum(abs(hflat)**2))
            if abs(complex_flux.real)>1e-7*energy:raise ValueError('A closed complex auxiliary carries unresolved real power.')
            power=energy
        if not np.isfinite(power) or power<=1e-14:
            raise ValueError(f'Unresolved forward or reactive flux for beta={beta}, flux={complex_flux}, eigen residual={residual}.')
        anchor=eflat[int(np.argmax(np.abs(eflat)))]
        factor=np.exp(-1j*np.angle(anchor))/np.sqrt(power)
        E=np.stack([el,et1,et2]).reshape(3,ny,nz)*factor
        H=np.stack([hl,ht1,ht2]).reshape(3,ny,nz)*factor
        intensity=np.abs(E)**2
        masks=[((np.abs(y[:,None])>=ly/2-pml_um)|(np.abs(z[None,:])>=lz/2-pml_um)) if pml_um else np.zeros((ny,nz),bool)
               for y,z in [(yn,zn),(yh,zn),(yn,zh)]]
        tail=float(sum(a[m].sum() for a,m in zip(intensity,masks))/intensity.sum())
        result.append(dict(beta=beta,n_eff=beta/k0,E=E,H=H,residual=residual,pml_fraction=tail,reactive=reactive or complex_pair,complex_auxiliary=complex_pair,
                           **({"transverse_mirror":sector_control} if sector_control else {}),
                           eps=np.stack([ex,ey,ez]),dA=dy*dz,transverse_Ez_fraction=float(intensity[2].sum()/intensity[1:].sum())))
    return result


def guided_vector_section(section, **settings):
    """Recover physical external channels when an open-domain eigensolve returns a PML pole."""
    modes=solve_vector_section(section,**settings)
    if not settings["pml_um"] or not any(m["pml_fraction"]>.5 for m in modes):
        return modes
    if settings.get("allow_reactive"):
        raise ValueError("Open auxiliary modes need a separately defined radiation basis.")
    seeds=solve_vector_section(section,**{**settings,"pml_um":0.})
    rejected=[{"n_eff":[m["n_eff"].real,m["n_eff"].imag],"pml_intensity_fraction":m["pml_fraction"]}
              for m in modes if m["pml_fraction"]>.5]
    candidates=[m for m in modes if m["pml_fraction"]<=.5 and not m["reactive"]]

    def field(mode):
        normalized=[]
        for component in ("E","H"):
            a=mode[component][1:].ravel()
            normalized.append(a/np.linalg.norm(a))
        return np.concatenate(normalized)/np.sqrt(2)

    templates=np.stack([field(m) for m in seeds]).conj()
    def identity(candidate,seed):
        overlaps=templates@field(candidate)
        magnitudes=np.abs(overlaps)
        alternatives=np.delete(magnitudes,seed)
        runner=float(alternatives.max()) if alternatives.size else 0.
        return float(magnitudes[seed]),float(magnitudes[seed]-runner),float(np.angle(overlaps[seed]))

    accepted=[]
    for index,seed in enumerate(seeds):
        eligible=[(identity(q,index),q) for q in candidates]
        eligible=[(metrics,q) for metrics,q in eligible if metrics[0]>=.95 and metrics[1]>=.05]
        if not eligible:
            shift=float(seed["n_eff"].real)+.001
            fresh=solve_vector_section(section,**{**settings,"guess_index":shift,"mode_count":1})[0]
            metrics=identity(fresh,index)
            if fresh["pml_fraction"]>.5 or fresh["reactive"] or metrics[0]<.95 or metrics[1]<.05:
                raise ValueError("An external physical mode could not be identified apart from an absorbing-boundary pole. "
                                 "Reduce the exposed ports or increase the transverse window.")
            eligible=[(metrics,fresh)]
        (score,margin,rotation),physical=max(eligible,key=lambda row:row[0][0])
        gauge=np.exp(-1j*rotation)
        accepted.append(dict(physical,E=physical["E"]*gauge,H=physical["H"]*gauge,
            open_port_identity={"reference":"same material and transverse grid, periodic physical seed",
                                "periodic_seed_n_eff":[seed["n_eff"].real,seed["n_eff"].imag],
                                "tangential_EH_overlap":score,"margin_over_other_seeds":margin,
                                "gauge_rotation_rad":-rotation,"rejected_initial_poles":rejected}))
    return accepted
