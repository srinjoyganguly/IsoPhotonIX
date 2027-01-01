"""Straight 3:1 tangent of the matched-wall ring on a periodic Yee lattice."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts import ring_oblique30 as o
from scripts.ring_oblique30 import SI, OX, sp, check

S = np.sqrt(10)
NX, NY = -1/S, 3/S
OFFSETS = [(3*j-i,3*i+j) for i,j in o.OFFSETS]
PLAN = o.EV/"ring-slope01.md"


def fraction(p, r):
    # The projection of the dual square is a sum of independent
    # uniforms of full widths 3 and 1 in p units.
    def cdf(q):
        return np.where(q <= -2, 0, np.where(q < -1, (q+2)**2/6,
               np.where(q <= 1, .5+q/3, np.where(q < 2, 1-(2-q)**2/6, 1))))
    half_width = .2*r*S
    return (cdf(half_width-p)-cdf(-half_width-p)).clip(0,1)


def links(f, g, s, b):
    """Solve both normal D and tangential E jump equations on shared edge pairs."""
    def diagonal(fill, normal):
        t = b*OX + (1-s-b) + s*(1+(SI-1)*fill)
        w = 1/(b*OX + (1-s-b) + s/(1+(1/SI-1)*fill))
        return t,w,1/t + (w-1/t)*normal**2
    ex, wx, a = diagonal(f,NX)
    ey, wy, d = diagonal(g,NY)
    i = np.arange(f.size)
    j = np.stack([(i+p)%f.size for p,t in OFFSETS])
    cap = np.sqrt(np.maximum(0,np.minimum((a-1/SI)*(d[j]-1/SI),(1-a)*(1-d[j]))))/4
    target = NX*NY*((wx-1/ex)+(wy-1/ey)[j])/8
    L = np.clip(target,-cap,cap)
    edge = lambda x:(x>1e-10)&(x<1-1e-10)
    active = (cap>1e-12)&(edge(f)|edge(g[j]))
    u, v = np.nonzero(active)[1], j[active]
    bounds = cap[active]
    count = len(u)
    # Only partially filled cells can have off-diagonal inverse permittivity.
    check(np.max(abs(L[~active])) <= 1e-12,"inactive links")
    H = np.zeros((4,f.size,count))
    col = np.arange(count)
    H[0,u,col] = NY
    H[1,u,col] = NX*ey[v]
    H[2,v,col] = NX
    H[3,v,col] = -NY*ex[u]
    rhs = np.r_[NX*(wx-a),NY*(a*ex-1),NY*(wy-d),NX*(1-d*ey),1e-5*L[active]/bounds]
    H = np.vstack([H.reshape(-1,count)*bounds,1e-5*np.eye(count)])
    x = o.lsq_linear(H,rhs,bounds=(-1,1),method="bvls",tol=1e-14)
    scale = np.linalg.norm(H,axis=0)
    z = x.x*scale
    grad = np.max(abs(z-(z-H.T@x.fun/scale).clip(-scale,scale)))
    L[active] = x.x*bounds
    margin = np.min(16*(cap**2-L**2))
    check(x.success and grad<=2e-6 and margin>=-2e-7,"reciprocal static jump")
    return a,d,L,grad,margin


def material(r,crop,z,phase):
    n,m = np.ceil([S*r*crop,r*crop]).astype(int)
    p0 = 3.1*r*S-.5+phase
    p = np.arange(-n,n)+round(p0)-p0
    f,g,h = [fraction(p+offset,r) for offset in (-.5,1.5,0)]
    # Suppress sub-ulp voids in the fully filled dual cell.
    for fill in (f,g,h):
        fill[fill<1e-10] = 0
        fill[fill>1-1e-10] = 1
    def layers(offset):
        v = np.arange(-m,m+1)-z+offset-.5
        return np.diff(v.clip(-.09*r,.09*r)),np.diff(np.minimum(v,-.09*r))
    s,b = layers(.5)
    inv_z = 1/(h[:,None]/(s/SI+b/OX+1-s-b)+(1-h[:,None])/(b/OX+1-b))
    s,b = layers(0)
    a = np.broadcast_to(1/(b*OX+1-b),inv_z.shape).copy()
    d = a.copy()
    L = np.zeros((4,*a.shape))
    checks = []
    for k in np.flatnonzero(s>1e-12):
        a[:,k],d[:,k],L[:,:,k],grad,margin = links(f,g,s[k],b[k])
        checks.append((grad,margin))
    return np.stack([a,d,inv_z]),L,np.array(checks)


def operators(r,beta,D,L,audit):
    _,n,m = D.shape
    I = sp.eye(n*m,format="csr")
    p,k = np.indices((n,m))
    shift = lambda j,l=0:I[(((p+j)%n)*m+(k+l)%m).ravel()]
    t = np.exp(1j*beta/(r*S))
    x,y,z = r*(t**3*shift(-1)-I),r*(t*shift(3)-I),r*(shift(0,1)-I)
    C = sp.bmat([[None,-z,y],[z,None,-x],[-y,x,None]],format="csr")
    K = sum(sp.diags(w.ravel()*t**b)@shift(a) for (a,b),w in zip(OFFSETS,L))
    u,v,w = [sp.diags(x.ravel()) for x in D]
    M = sp.bmat([[u,K,None],[K.getH(),v,None],[None,None,w]],format="csr")
    if audit:
        h = np.exp(2j*np.pi*(p/n+k/m))
        d = r*(np.array([t**3/h[1,0],t*h[3,0],h[0,1]])-1)
        wave = (np.array([d[1],-d[0],0])[:,None,None]*h).ravel()
        check(np.linalg.norm(C@(C.getH()@wave)/np.vdot(d,d)-wave)<1e-10*np.linalg.norm(wave),"plane wave")
        f = np.random.default_rng(117).normal(size=D.shape)
        g = D*f+0j
        for (i,j),l in zip(o.OFFSETS,L):
            q = (p-i+3*j)%n
            g[0] += t**(3*i+j)*l*f[1,q,k]
            g[1,q,k] += t**(-3*i-j)*l*f[0]
        check(np.linalg.norm(M@f.ravel()-g.ravel())<1e-10*np.linalg.norm(g),"direct links")
    return C,M,t


def solve(r,c,z,phase,k0,dt,bracket=None):
    D,L,static = material(r,c,z,phase)
    target = (2*np.sin(k0*dt/2)/dt)**2
    dual = bracket is not None
    b = 1.93*k0
    previous, trace = None,[]
    for it in range(2 if dual else 7):
        if dual:
            b = k0*(bracket+(-1)**it*1e-6)
        C,M,t = operators(r,b,D,L,it==0)
        A = M@C.getH()@C if dual else C@M@C.getH()
        if not dual:
            check(abs(A-A.getH()).max() < 1e-10,"Hermitian")
        sigma = target*(.995 if dual else .975)
        lu = o.splu((A-sigma*sp.eye(D.size)).tocsc(),permc_spec="MMD_AT_PLUS_A")
        op = o.LinearOperator(A.shape,matvec=lu.solve,dtype=A.dtype)
        fn = sp.linalg.eigs if dual else o.eigsh
        w,h = fn(A,1 if dual else 3,sigma=sigma,OPinv=op,ncv=14,tol=1e-10,
                 v0=np.random.default_rng(725).normal(size=D.size))
        del op,lu
        if dual:
            check((w[0].real-target)*(-1)**it>0 and np.linalg.norm(A@h[:,0]-target*h[:,0])<1e-5,"dual root")
            trace.append(w[0].real-target)
            continue
        x,y,v = (M@(C.getH()@h)).reshape((*D.shape,3))
        norm = lambda a:np.sum(abs(a)**2,axis=(0,1))
        a = norm((3*t*np.roll(y,2,axis=0)-x)/S)
        te = a/(a+norm(v))
        i, = np.flatnonzero((te>.65)&(w>0)&(w<(2*r*np.sin(b/(2*r)))**2/OX))
        ev,field = w[i],h[:,i]
        def ray(q):
            curl,inv,_ = operators(r,b+q,D,L,False)
            e = curl.getH()@field
            return np.vdot(e,inv@e).real
        slope = (ray(.0001)-ray(-.0001))/.0002
        overlap = abs(np.vdot(previous,field)) if previous is not None else 1.
        error = np.linalg.norm(A@field-ev*field)/ev
        check(slope>0 and b/k0>1.4441 and overlap>.95 and error<=1e-8,"guided mode")
        trace.append([b/k0,te[i],overlap,slope,error,ev/target-1])
        print(trace[-1],flush=True)
        if abs(ev/target-1)<=1e-8:
            return dict(index=b/k0,trace=trace,gradient=static[:,0].max(),margin=static[:,1].min())
        b -= (ev-target)/slope
        previous = field
    check(dual,"root did not converge")
    return trace


def prediction():
    a,b = (o.EV/f"ring-{s}30.json.gz" for s in ("oblique","tilt"))
    check(o.digest(a)=="31cf8203740d35a089fb2316f89b4beb8edf42c247b2e30f5a26cb1c63ff66b2"
          and o.digest(b)=="72fdba243d6f1a8970681d6593c935db4aec82b8f59af8dd1a09a526404e7df9","controls")
    load = lambda f:json.loads(gzip.decompress(f.read_bytes()))
    out = {}
    for key,v in load(a).items():
        n = -np.diff(v["index"],axis=-1)[:,:,0]
        tilt = np.array(load(b)[key]["delta"])
        out[key] = dict(first=(.64*n[0]+.36*n[1:]).tolist(),
                        second=(tilt[:,None]+.28*(n[0]-n[1:])).tolist())
    return dict(predicted=out,plan=o.digest(PLAN),solver=o.digest(__file__))


def stage(data,home,name):
    forecast = home/"forecast.json"
    inputs = prediction()
    if name=="predict":
        with forecast.open("x") as stream:
            json.dump(inputs,stream,allow_nan=False)
        return
    check(json.loads(forecast.read_bytes())==inputs,"prediction changed")
    r = int(name[:2])
    suffix = name[3:]
    dual = suffix=="bracket"
    i,j,h = (0,0,0) if dual else map(int,suffix)
    check(r in (24,28) and {i,j,h}<={0,1} and name[2]=="-","case code")
    _,pins,dt,p = o.setup(data,r,h/2)
    pins.update(forecast=o.digest(forecast),case=name)
    bracket = None
    if dual:
        ref = home/f"{r}-000.json"
        row = json.loads(ref.read_bytes())
        check(row["inputs"]==dict(pins,case=ref.stem),"wrong reference")
        bracket = row["result"]["index"]
        pins["primal"] = o.digest(ref)
    result = solve(r,(1.45,1.65)[j],h/2,i/2,2*np.pi/p["lambda_um"],dt,bracket)
    with (home/f"{name}.json").open("x") as f:
        json.dump(dict(inputs=pins,result=result),f,allow_nan=False)


if __name__ == "__main__":
    import resource
    resource.setrlimit(resource.RLIMIT_AS,(2560*1024**2,)*2)
    stage(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
