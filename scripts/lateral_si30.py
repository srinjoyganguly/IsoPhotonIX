"""Steady standing-wave illumination. Run python -m scripts.lateral_si30 DIRECTORY OUTPUT.gz.

All coordinates inside the solver are normalised by the film depth. Cosines
are orthonormal with respect to the lateral mean. The incident mode carries
unit normal power, with exp(-i omega t) and +z into the film.
"""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from scripts import heat_volume
from backend import thermo_optic as film

PLAN = Path(__file__).resolve().parents[1]/'docs/verification/lateral-si30-protocol.json'
PIN = '1dd3acc103c6e31a6ad1eda9a07fb5eeed08f773bbf8172320c3fd5efbc1697b'
POWER = 1.2e9


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plane(width, modes, points):
    length = .5
    wave = 2/(1/1.68+1/1.42)
    k = 2*np.pi*length/wave
    x = np.pi*(np.arange(points)+.5)/points
    orders = np.arange(1, 2*modes, 2)
    basis = np.sqrt(2)*np.cos(x[:, None]*orders)
    transverse = orders*np.pi*length/width
    beta = np.sqrt(k*k-transverse**2+0j)
    incident = np.eye(modes)[0]/np.sqrt(beta[0].real/k)
    return basis, k, transverse, beta, incident


def report(amplitude, q, beta, k, temperature, thermal):
    weights = beta.real/k
    loss = q.mean()
    return dict(t=temperature, q=q, s=amplitude, A=loss, third=weights[1]*abs(amplitude[1,1])**2,
                optics=abs(1-np.sum(abs(amplitude)**2 @ weights)-loss),
                heat=abs(thermal/loss-1))


def primary(width, eta, n, start=300.):
    from scipy.linalg import expm
    from scipy.sparse import block_diag, eye, hstack, vstack
    from scipy.sparse.linalg import spsolve

    m, depth = 4, 2*n
    b, k, a, beta, inc = plane(width, m, n)
    top = np.hstack((1j*np.diag(beta), np.eye(m)))
    bottom = np.hstack((-1j*np.diag(beta), np.eye(m)))
    zeros = np.zeros((m, 2*m*depth))
    rhs = np.r_[2j*beta*inc, np.zeros(2*m*depth+m)]
    temp = np.full((n, depth), start)
    # Sparse interface matching avoids long products of evanescent factors.
    closure = 0.
    for step in range(1,101):
        eps = film._index(temp, np.pi/k, eta)**2
        g = np.zeros((depth, 2*m, 2*m), complex)
        g[:, :m, m:] = np.eye(m)
        g[:, m:, :m] = np.diag(a*a)-k*k*((b.T*eps.T[:, None, :])@b)/n
        p = block_diag(-expm(g/depth))
        join = hstack([p, np.zeros((2*m*depth,2*m))]) + eye(p.shape[0], p.shape[1]+2*m, k=2*m)
        boundary = vstack([np.hstack([top, zeros]), join, np.hstack([zeros, bottom])])
        y = spsolve(boundary.tocsc(), rhs).reshape(depth+1, 2*m)
        s = np.array([y[0,:m]-inc, y[-1,:m]])
        density = np.zeros_like(temp)
        for u, w in zip(film.NODES, film.WEIGHTS, strict=True):
            mode = (expm(g*((u+1)/(2*depth))) @ y[:-1,:,None])[:,:m,0]
            density += .5*w*abs(b @ mode.T)**2
        q = k*eps.imag*density
        result = heat_volume.solve([width, 1., .5], q[:,None,:]*POWER/film.THICKNESS,
            film.CONDUCTIVITY, 1.6e6, start, [300.]*6, [0.]*4+[np.inf]*2)
        new = result['steady_k'][:,0,:]
        data = report(s, q, beta, k, new, result['steady_outward_w'].sum()/(POWER*width*1e-12))
        closure = max(closure, data['optics'], data['heat'])
        residual = np.max(abs(new-temp))
        if residual<=1e-9:
            return dict(**data, closure=closure, iterations=step)
        temp = new
    raise ArithmeticError(f'Failed {residual:g} K')


def collocation(width, eta, m, n):
    """Simultaneous continuous-depth equations with vacuum DtN conditions."""
    from scipy.integrate import solve_bvp, simpson

    b, k, a, beta, inc = plane(width, m, 64)
    h = 2*np.pi*np.arange(m)
    d = np.sqrt(2)*np.cos((np.arange(64)[:,None]+.5)/64*h)
    d[:,0] = 1
    scale = POWER*.5e-6/1.4
    f = .5*(1/1.68+1/1.42)

    def unpack(y):
        r,i,u,v,t,g = np.split(y,6)
        return r+1j*i, u+1j*v, t, g

    def local(y, optical=b, thermal=d):
        e, _, t, _ = unpack(y)
        p = .81**2*(1-eta*scale*(thermal @ t))**2
        eps = 2.25+.8*p/(p-f*f-.06j*f)
        field = optical @ e
        return field*eps, k*eps.imag*abs(field)**2

    def equations(_, y):
        e, u, t, g = unpack(y)
        de, q = local(y)
        v = a[:,None]**2*e-(k*k/64)*(b.T @ de)
        j = (h[:,None]*.5/width)**2*t-(d.T @ q)/64
        return np.vstack([u.real, u.imag, v.real, v.imag, g, j])

    def boundary(left, right):
        x, u, r, _ = unpack(left)
        y, v, t, _ = unpack(right)
        a = np.r_[u+1j*beta*(x-2*inc), v-1j*beta*y]
        return np.r_[a.real, a.imag, r, t]

    z = np.linspace(0,1,41)
    result = solve_bvp(equations, boundary, z, np.zeros((6*m,len(z))), tol=1e-7, max_nodes=4000)
    if not result.success:
        raise ArithmeticError(result.message)
    e, _, _, g = unpack(result.sol([0.,1.]))
    amps = np.array([e[:,0]-inc, e[:,1]])
    z = np.linspace(0.,1.,2049)
    loss = simpson(local(result.sol(z))[1].mean(0), x=z)
    summary = report(amps, loss, beta, k, None, g[0,0]-g[0,1])
    def sample(n):
        x = (np.arange(n)[:,None]+.5)/n
        basis = np.sqrt(2)*np.cos(x*h)
        basis[:,0] = 1
        y = result.sol((np.arange(2*n)+.5)/(2*n))
        return 300+scale*(basis @ unpack(y)[2]), local(y, plane(width,m,n)[0], basis)[1]
    summary['t'], summary['q'] = sample(n)
    summary['sample'] = sample
    return summary


def slab(width):
    """Closed TE Airy amplitudes in a homogeneous film at the selected angle."""
    _, k, h, beta, inc = plane(width,4,16)
    freq = k/np.pi
    eps = 2.25+.8/(1-(freq/.81)**2-1j*.06*freq/.81**2)
    u = np.sqrt(k*k*eps-h[0]**2)
    r = (beta[0]-u)/(beta[0]+u)
    p = np.exp(1j*u)
    return np.array([r*(1-p*p), (1-r*r)*p])*inc[0]/(1-r*r*p*p)


def check(width, eta):
    six = collocation(width,eta,6,192)
    four = collocation(width,eta,4,192)
    def errors(row):
        return [np.max(abs(row['t']-six['t'])), np.max(abs(row['s']-six['s'][:,:4])),
                np.linalg.norm(row['q']-six['q'])/np.linalg.norm(six['q'])]
    modal = errors(four)
    bvp = max(z[key] for z in (four,six) for key in ('optics','heat'))
    closure = warm = airy = 0.
    steps, grid = [], []
    for n in [24,48,96,192]:
        main = primary(width,eta,n)
        closure = max(closure,main['closure'])
        steps.append(main['iterations'])
        # Evaluate the independent continuous solution at the same points.
        ref = six['t'] if n==192 else six['sample'](n)[0]
        grid.append(float(np.max(abs(main['t']-ref))))
        if n==48:
            alt = primary(width,eta,n,350.)
            warm = np.max(abs(main['t']-alt['t']))
            closure = max(closure,alt['closure'])
        if not eta:
            airy = max(airy,np.max(abs(main['s'][:,0]-slab(width))),np.max(abs(main['s'][:,1:])))
    fine = errors(main)
    order = np.log2(grid[-2]/grid[-1])
    passed = bool(closure<=1e-10 and warm<=1e-7 and airy<=1e-10 and bvp<=1e-8 and order>=1.75
                  and max(fine[0],modal[0])<.01 and max(fine[1],modal[1])<1e-5 and fine[2]<=.001)
    third = [r['third'] for r in (main,four,six)]
    resolved = passed and min(third)>1e-8 and max(abs(v/third[-1]-1) for v in third[:2])<=.01
    return dict(W=width, eta=eta, A=main['A'], peak=float(main['t'].max()),
        third=third, resolved=bool(resolved), passed=passed, steps=steps, warm=warm, airy=airy,
        grid=grid, order=order, fine=fine, modal=modal, closure=closure, bvp=bvp)


def main(folder):
    import scipy

    plan = json.loads(PLAN.read_bytes())
    if (sha(PLAN)!=PIN or sha(heat_volume.__file__)!=plan['heat_volume']
            or sha(PLAN.with_name('thermo-si30-protocol.json'))!=plan['parent']):
        raise ValueError('Changed experiment')
    meta = dict(plan=PIN, code=sha(__file__), film=sha(film.__file__),
                numpy=np.__version__, scipy=scipy.__version__)
    folder.mkdir(exist_ok=True)
    rows = []
    for i,(w,e) in enumerate([(1.2,0.), (1.2,5e-4), (3.,0.), (3.,5e-4), (3.,-5e-4)]):
        path = folder/f'{i}.json'
        if not path.exists():
            data = json.dumps(dict(meta=meta,result=check(w,e)),allow_nan=False)
            temp = path.with_suffix('.tmp')
            with temp.open('x') as f:
                f.write(data)
            temp.rename(path)
        row = json.loads(path.read_bytes())
        r = row['result']
        if row['meta']!=meta or (w,e)!=(r['W'],r['eta']):
            raise ValueError('Changed checkpoint')
        rows.append(r)
        print(w,e,r['peak'],r['third'],r['fine'],r['order'],r['passed'],flush=True)
    return dict(**meta, rows=rows)


if __name__=='__main__':
    raw = json.dumps(main(Path(sys.argv[1])), allow_nan=False, separators=(',',':')).encode()
    with Path(sys.argv[2]).open('xb') as f:
        f.write(gzip.compress(raw,mtime=0))
