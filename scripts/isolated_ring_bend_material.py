"""Finite-height half annulus with tangent leads, using the loaded-ring wall rule.

The ring occupies y <= 0 and its two vertical straight leads occupy y >= 0.
The optional horizontal bus lies below it. All dimensions are in micrometres.
"""
import numpy as np

from scripts.ring_wall_tensor import in_plane_inverse


def _disk_rectangle(x0, x1, y0, y1, radius):
    """Exact intersection area of a disk with each axis-aligned rectangle."""
    def primitive(x, y):
        a = np.minimum(np.abs(x), radius)
        b = np.minimum(np.abs(y), radius)
        cutoff = np.minimum(a, np.sqrt(np.maximum(0., radius**2 - b**2)))

        def segment(t):
            return .5 * (t*np.sqrt(np.maximum(0., radius**2-t*t))
                         + radius**2*np.arcsin(t/radius))

        return np.sign(x)*np.sign(y)*(b*cutoff + segment(a) - segment(cutoff))

    return (primitive(x1, y1) - primitive(x0, y1)
            - primitive(x1, y0) + primitive(x0, y0))


def _strip(axis, center, width, dx):
    lo = np.maximum(axis - dx/2, center-width/2)
    hi = np.minimum(axis + dx/2, center+width/2)
    return np.clip((hi-lo)/dx, 0., 1.)


def half_ring_planar(xs, ys, dx, radius, width, gap, role):
    """Return Si area fraction and local in-plane wall normal at each Yee site."""
    shape = (len(xs), len(ys))
    if role == 'bus-reference':
        bus = _strip(ys, -radius-width-gap, width, dx)
        return np.broadcast_to(bus, shape), np.zeros(shape), np.ones(shape)
    if role == 'leg-reference':
        # Parallel independent straight ports allow projection at either leg.
        legs = _strip(xs, -radius, width, dx) + _strip(xs, radius, width, dx)
        return np.broadcast_to(legs[:, None], shape), np.ones(shape), np.zeros(shape)
    if role not in ('coupler', 'bend'):
        raise ValueError('Unknown half-ring material role.')

    x, y = xs[:, None], ys[None, :]
    x0, x1 = x - dx/2, x + dx/2
    y0, y1 = np.minimum(y-dx/2, 0.), np.minimum(y+dx/2, 0.)
    outer = _disk_rectangle(x0, x1, y0, y1, radius+width/2)
    inner = _disk_rectangle(x0, x1, y0, y1, radius-width/2)
    arc = np.clip((outer-inner)/dx**2, 0., 1.)
    arc[arc<1e-10] = 0.
    arc[arc>1-1e-10] = 1.
    upper = np.clip((y + dx/2)/dx, 0., 1.)
    legs = (_strip(xs, -radius, width, dx) + _strip(xs, radius, width, dx))[:, None]*upper
    silicon = np.clip(arc + legs, 0., 1.)
    radial = np.hypot(x, y)
    inv_radius = np.divide(1., radial, where=radial>0, out=np.zeros(shape))
    # At the seam the circular wall has the same horizontal normal as the leads.
    curved = (y<0) & (arc>0) & (arc<1)
    nx = np.where(curved, x*inv_radius, 1.)
    ny = np.where(curved, y*inv_radius, 0.)
    if role == 'coupler':
        bus = _strip(ys, -radius-width-gap, width, dx)[None, :]
        if np.any((bus>1e-10) & (silicon>1e-10)):
            raise ValueError('Mesh merges separate Si walls in an interface cell.')
        nx = np.where(bus>0, 0., nx)
        ny = np.where(bus>0, 1., ny)
        silicon += bus
    return silicon, nx, ny


def half_ring_inverse(g, role, planar=half_ring_planar):
    """Build the loaded-ring physical model at native staggered electric locations."""
    shape = tuple(g['shape'])
    dx = 1/g['resolution']
    x0, y0, z0 = g['origin_um']
    axes = [origin+np.arange(count)*dx for count, origin in zip(shape, (x0,y0,z0))]
    width, height, radius, gap = (g[k] for k in ('width_um','height_um','radius_um','edge_gap_um'))
    si, sub, top = (g[k]**2 for k in ('silicon_index','substrate_index','top_index'))
    inv = np.zeros((9,*shape), np.float32)
    for c in range(3):
        x, y, z = [nodes+(.5*dx if c == axis else 0.) for axis,nodes in enumerate(axes)]
        fill, nx, ny = planar(x, y, dx, radius, width, gap, role)
        slab = np.clip((np.minimum(z+dx/2,height/2)-np.maximum(z-dx/2,-height/2))/dx,0.,1.)
        below = np.clip((-height/2-(z-dx/2))/dx,0.,1.)
        for k, (depth, oxide) in enumerate(zip(slab, below)):
            if c == 2:
                inside = 1/(oxide/sub + depth/si + (1-oxide-depth)/top)
                outside = 1/(oxide/sub + (1-oxide)/top)
                inv[8,:,:,k] = 1/(fill*inside + (1-fill)*outside)
            else:
                xx, xy, yy = in_plane_inverse(fill, nx, ny, depth, oxide, si, sub, top)
                if c == 0:
                    inv[0,:,:,k], inv[1,:,:,k] = xx, xy
                else:
                    inv[3,:,:,k], inv[4,:,:,k] = xy, yy
    return inv
