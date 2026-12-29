"""PEC waveguide with exact axial derivative. Distances in micrometres, c=1.

Exp(i beta x - i omega t), real unknowns (Ex/i, Ey, Ez).
The curl stencil returns omega*(i Hx, Hy, Hz) in impedance-normalised units.
"""
import numpy as np


def axis(width, span, n, centre):
    a, b = centre-width/2, centre+width/2
    def extend(start, end):
        step, out = width/n, []
        while start < end:
            step = min(step*1.075, .1)
            start = min(start+step, end)
            out.append(start)
        return np.array(out)
    x = np.r_[-extend(-a, span/2)[::-1], np.linspace(a, b, n+1), extend(b, span/2)]
    edge = (x[:-1]+x[1:])/2
    return x, (edge > a) & (edge < b)


def geometry(n, width, box, q):
    if width is None:
        y, z = [np.linspace(0, extent, count+1) for extent, count in zip(box, [n, 2*n])]
        return y, z, np.full((n, 2*n), 3.48**2)
    y, core_y = axis(width, box[0], round(4*n*width), 1.25)
    z, core_z = axis(.25, box[1], n, q/48)
    mask = core_y[:, None] & core_z
    if abs((np.outer(np.diff(y), np.diff(z))*mask).sum()-.25*width) > 1e-12:
        raise ValueError("Lost a silicon face")
    return y, z, np.where(mask, 3.48**2, 1.45**2)


def average(x, axis):
    u = np.moveaxis(x, axis, 0)
    return np.moveaxis((u[1:]+u[:-1])*.5, 0, axis)


def volumes(cell):
    return average(average(cell, 0), 1), average(cell, 1), average(cell, 0)


def operator(y, z, eps, k):
    from scipy.sparse import bmat, diags, eye, kron
    def diff(x):
        # Tangential electric samples on the two PEC walls are zero.
        h = np.diff(x)
        return diags(1/h) @ diags([1., -1.], [0, -1], shape=(len(h), len(h)-1))
    m, n = eps.shape
    dy, dz = diff(y), diff(z)
    b = 2*np.pi*k
    curl = bmat([[None, -kron(eye(m), dz), kron(dy, eye(n))],
                 [kron(eye(m-1), dz), None, -b*eye((m-1)*n)],
                 [-kron(dy, eye(n-1)), b*eye(m*(n-1)), None]], format="csr")
    area = np.outer(np.diff(y), np.diff(z))
    _, ey, ez = volumes(area)
    mass = np.concatenate([a.ravel() for a in volumes(eps*area)])
    lengths = np.concatenate([a.ravel() for a in (area, ez, ey)])
    return curl, mass, lengths


def solve(raw, n, width, box, q, k):
    from scipy.sparse import diags
    from scipy.sparse.linalg import eigsh
    y, z, eps = geometry(n, width, box, q)
    curl, mass, lengths = operator(y, z, eps, k)
    d = diags(np.sqrt(lengths)) @ curl @ diags(1/np.sqrt(mass))
    target = 1/1.55 if width else .99*np.hypot(k, .5/box[1])/3.48
    v0 = np.random.default_rng(351).standard_normal(len(mass))
    lam, u = eigsh((d.T @ d).tocsc(), k=1, sigma=(2*np.pi*target)**2,
                   which="LM", tol=1e-12, v0=v0, ncv=12)
    e = u[:, 0]/np.sqrt(mass)
    with raw.open("xb") as f:
        np.savez_compressed(f, y=y, z=z, E=e)
    return dict(frequency=float(np.sqrt(lam[0])/(2*np.pi)),
                dofs=len(e), cells=int(eps.size), minimum_step_um=min(np.diff(y).min(), np.diff(z).min()))
