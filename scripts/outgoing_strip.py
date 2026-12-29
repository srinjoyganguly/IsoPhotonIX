"""Outgoing solution of the x-invariant staggered Maxwell lattice in homogeneous oxide."""
import numpy as np

B=2.1249983698346497
K=2*np.pi/1.55


def contrast(w,r,k):
    """Direct intersection of each component's staggered unit square with the core."""
    x=np.arange(3*r)-1.5*r
    def cover(axis,size):
        return np.clip(size*r/2+.5-abs(axis),0,1)
    core=(12.075663669334666**.5+1j*k)**2
    if not k:
        core=core.real
    u,v=cover(x,w/1000)[:,None],cover(x,.22)[None,:]
    def normal(size):
        z=cover(x+.5,size)
        return B*z*(core-B)/(core-z*(core-B))
    return np.stack([u*v*(core-B),normal(w/1000)[:,None]*v,u*normal(.22)[None,:]])


def decay(a,r):
    """At negative real a use the outgoing continuation a-i0 for exp(-i omega t)."""
    if np.isrealobj(a) and np.any(a<0):
        a=np.asarray(a,dtype=complex)
        a.imag=-0.
    return 2*np.arcsinh(np.sqrt(a)/(2*r))


def green(beta,r,n,L):
    """Integrate the free lattice pole in y exactly, then use n angles along z."""
    gap=beta**2-K**2*B
    theta=np.pi*np.fft.fftfreq(n)
    s=decay(gap+(2*r*np.sin(theta))**2,r)
    j=np.arange(-L,L+1)
    spectrum=np.exp(-abs(j[:,None])*s)/(2*r*r*np.sinh(s))
    g=np.fft.ifft(spectrum,axis=1)[:,j]
    if np.isrealobj(beta):
        g=g.real
    return g


def matrix(index,r,sites,t,n):
    """I - sqrt(chi) G sqrt(chi) in the basis (Ex/i, Ey, Ez).

    With F forward and D backward, curl_D curl_F = F D^T - (D^T F) I.
    Thus G=(K^2 I + F D^T / B) g. No exterior grid is part of this solve.
    """
    beta=K*index
    if beta.real<=np.sqrt(B):
        raise ValueError("Expected a bound-mode search above the cladding light line")
    c,y,z=sites
    L=int(max(np.ptp(y),np.ptp(z)))+2
    g=green(beta,r,n,L)
    blocks=[]
    for a in range(3):
        f=(beta*g if not a else r*(np.roll(g,-1,a-1)-g))
        line=[]
        for b in range(3):
            v=(-beta*f if not b else r*(f-np.roll(f,1,b-1)))/B
            if a==b:
                v+=K*K*g
            dy=y[c==a,None]-y[c==b]
            dz=z[c==a,None]-z[c==b]
            line.append(v[L+dy,L+dz])
        blocks.append(line)
    m=-t[:,None]*np.block(blocks)*t
    m.flat[::len(t)+1]+=1
    return m


def root(r,sites,t):
    """Use the reaction to a unit mean Ez constraint as a scalar secular function."""
    u=(sites[0]==2).astype(t.dtype)
    u/=np.linalg.norm(u)
    prev=None
    index=1.80
    for step in range(16):
        m=matrix(index,r,sites,t,16*r)
        a=np.empty((len(u)+1,)*2,dtype=m.dtype)
        a[:-1,:-1],a[-1,:-1],a[:-1,-1],a[-1,-1]=m,u,u,0.
        q=np.linalg.solve(a,np.r_[np.zeros(len(u)),1.])
        f=q[-1]
        if abs(f)<1e-13:
            return index,q[:-1],step+1,float(np.linalg.norm(m@q[:-1])/np.linalg.norm(q[:-1]))
        new=1.79 if prev is None else index-f*(index-prev[0])/(f-prev[1])
        prev,index=(index,f),new
    raise ValueError("Constrained secular solve did not converge")


def endpoint(index,r,sites,t):
    """Bound omitted z images in the real symmetric lossless matrix.

    Exchange axes in the exact Green integral. Its absolute coefficient at z=j
    is <= exp(-s |j|)/(2 r^2 sinh(s)), s the minimum decay per cell. Quadrature
    aliases j+mn. Two opposite differences enlarge support by one z cell.
    """
    n=16*r
    m=matrix(index,r,sites,t,n)
    s=decay(K*K*(index**2-B),r)
    j=np.ptp(sites[2])+1
    images=np.exp(-s*(n-j))/(r*r*np.sinh(s)*(1-np.exp(-s*n)))
    bound=len(t)*max(abs(t))**2*(K*K+max(index*K,2*r)**2/B)*images
    lam,q=np.linalg.eigh(m)
    defect=np.linalg.norm(q.T@(m@q)-np.diag(lam))
    gram=np.linalg.norm(q.T@q-np.eye(len(t)))
    gap=min(abs(lam))
    return dict(index=index,negative=int(sum(lam<0)),gap=gap,image_norm=bound,
                congruence_error=defect,gram_error=gram,asymmetry=np.linalg.norm(m-m.T),
                resolved=bool(gram<1 and gap>defect+(1+gram)*bound+1e-10))


def reconstruct(index,r,chi,sites,x):
    """Independent 2D spectral inversion on a 16 um periodic box, checked by local curls."""
    beta=K*index
    n=16*r
    s=slice((n-3*r)//2,(n+3*r)//2)
    j=np.zeros((3,n,n),complex)
    j[:,s,s][sites]=x*np.sqrt(chi[sites])*np.array([1j,1,1])[sites[0]]
    j=np.fft.fft2(j)
    d=r*np.expm1(2j*np.pi*np.fft.fftfreq(n))
    f=(1j*beta,d[:,None],d[None,:])
    b=(f[0],-f[1].conj(),-f[2].conj())
    den=-sum(a*c for a,c in zip(f,b))-K*K*B
    div=sum(a*v for a,v in zip(b,j))/B
    e=np.stack([np.fft.ifft2((K*K*v+a*div)/den) for v,a in zip(j,f)])
    h=np.stack([np.fft.ifft2(-1j*K*(f[i-2]*j[i-1]-f[i-1]*j[i-2])/den) for i in range(3)])
    def curl(field,step):
        dx=1j*beta*field
        dy,dz=[(np.roll(field,-step,i)-field)*(step*r) for i in (1,2)]
        return np.stack([dy[2]-dz[1],dz[0]-dx[2],dx[1]-dy[0]])
    de=B*e
    de[:,s,s]+=chi*e[:,s,s]
    re=np.linalg.norm(curl(e,1)-1j*K*h)/(K*np.linalg.norm(h))
    rh=np.linalg.norm(curl(h,-1)+1j*K*de)/(K*np.linalg.norm(de))
    power=(np.vdot(h[2],e[1])-np.vdot(h[1],e[2])).real
    if not power>0:
        raise ValueError("Invalid axial flux")
    material=K*(chi.imag*abs(e[:,s,s])**2).sum()/power
    scale=np.sqrt(2*r*r/power)
    return dict(curls=[re,rh],material=material,balance=material-2*beta.imag),dict(
        E=e[:,s,s]*scale,H=h[:,s,s]*scale,beta=beta,eps=B+chi)


def mode(w,r,k):
    chi=contrast(w,r,k)
    sites=np.nonzero(chi)
    t=np.sqrt(chi[sites])
    index,x,count,residual=root(r,sites,t)
    diagnostics,fields=reconstruct(index,r,chi,sites,x)
    checks=[]
    if not k:
        checks=[endpoint(index+d,r,sites,t) for d in (-1e-6,1e-6)]
    return dict(index=[index.real,index.imag],iterations=count,residual=residual,
                endpoints=checks,**diagnostics),fields
