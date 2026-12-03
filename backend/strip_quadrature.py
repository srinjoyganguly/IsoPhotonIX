"""Integrate the intensity area across isotropic, axis-aligned strip interfaces."""
import numpy as np
from numpy.polynomial.legendre import leggauss


def _cells(nodes, width, order):
    nodes = np.asarray(nodes, dtype=float)
    if nodes.ndim != 1 or nodes.size < 3 or not np.isfinite(nodes).all():
        raise ValueError('Supply a finite, uniform periodic coordinate axis.')
    step = float(nodes[1] - nodes[0])
    if step <= 0 or not np.allclose(np.diff(nodes), step, rtol=1e-9, atol=0):
        raise ValueError('The saved mode needs a uniform periodic grid.')
    end = nodes[-1] + step
    # An unbounded transverse dimension is the analytic planar-slab limit.
    faces = np.array([]) if width is None else np.array([-width / 2, width / 2])
    if width is not None and (not np.isfinite(width) or width <= 0 or faces[0] <= nodes[0] or faces[1] >= end):
        raise ValueError('The centered strip must lie inside the integration window.')
    knots = list(np.r_[nodes, end])
    for face in faces:
        if np.min(np.abs(np.asarray(knots) - face)) > 1.e-9 * step:
            knots.append(face)
    knots = np.sort(knots)
    left, right = knots[:-1], knots[1:]
    center = (left + right) / 2
    index = np.floor((center - nodes[0]) / step).astype(int)
    native_left = nodes[index]
    touch = np.any((faces[:, None] >= native_left - 1.e-9 * step) &
                   (faces[:, None] <= native_left + step * (1 + 1.e-9)), axis=0)
    if width is None:
        overlaps = inner = np.ones(len(index), dtype=bool)
    else:
        overlaps = (native_left + step >= faces[0] - 1.e-9 * step) & (native_left <= faces[1] + 1.e-9 * step)
        inner = (center > faces[0]) & (center < faces[1])
    p, w = leggauss(order)
    fractions = (center + p[:, None] * (right - left) / 2 - native_left) / step
    return index, (index + 1) % len(nodes), fractions, w[:, None]*(right-left)/2, touch, overlaps, inner


def interface_mode_areas(y, z, electric, displacement, *, width_um, height_um,
                         epsilon_core, epsilon_cladding, order=3):
    """Return independent corner conventions for a strip with transverse y,z and propagation along x.

    E and D use the same gauge and units with D=epsilon*E in homogeneous regions.
    Native nodal fields are kept intact. Return areas in square micrometres.
    """
    if order not in (3, 4):
        raise ValueError('Choose three- or four-point Gaussian quadrature.')
    e = np.asarray(electric)
    d = np.asarray(displacement)
    if (e.shape != (3, len(y), len(z)) or d.shape != e.shape or
            not np.isfinite(e).all() or not np.isfinite(d).all() or
            not np.isfinite([epsilon_core, epsilon_cladding]).all() or
            min(epsilon_core, epsilon_cladding) <= 0):
        raise ValueError('Supply finite colocated E and D components and positive dielectric constants.')
    iy, jy, fy, wy, cy, oy, inside_y = _cells(y, width_um, order)
    iz, jz, fz, wz, cz, oz, inside_z = _cells(z, height_um, order)
    totals = np.zeros((3, 2))
    for start in range(0, len(iy), 32):
        s = slice(start, start + 32)
        yy, zz = cy[s, None] & oz[None, :], oy[s, None] & cz[None, :]
        corner = yy & zz
        inv = 1 / np.where(inside_y[s, None] & inside_z[None, :], epsilon_core, epsilon_cladding)
        corners = []
        for ys, zs in ((iy[s],iz), (jy[s],iz), (iy[s],jz), (jy[s],jz)):
            corners.append(np.concatenate((e[:, ys[:, None], zs], d[1:, ys[:, None], zs]), axis=0))
        for a in range(order):
            frac_y = fy[a, s, None]
            lower = corners[0] + frac_y * (corners[1] - corners[0])
            upper = corners[2] + frac_y * (corners[3] - corners[2])
            for b in range(order):
                field = lower + fz[b] * (upper - lower)
                i0, i1, i2, d1, d2 = np.abs(field)**2
                q1, q2 = (d1 * inv**2 - i1) * yy, (d2 * inv**2 - i2) * zz
                intensity = i0 + i1 + i2 + q1 + q2
                weights = wy[a, s, None] * wz[b]
                integral = np.array([np.sum(weights * intensity), np.sum(weights * intensity**2)])
                totals += integral
                if corner.any():
                    for index, correction in [(1,q2[corner]),(2,q1[corner])]:
                        totals[index] -= [np.sum(weights[corner] * correction),
                                          np.sum(weights[corner] * correction * (2*intensity[corner]-correction))]
    if np.any(totals[:,1] <= 0):
        raise ValueError('A mode area requires a nonzero field.')
    return dict(zip(('all-faces','y-priority','z-priority'), (totals[:,0]**2/totals[:,1]).tolist()))
