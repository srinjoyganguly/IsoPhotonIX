"""Disjoint axis-aligned cuboids covering exactly the labelled editor voxels."""
import numpy as np


def _xy_rectangles(plane):
    active = {}
    for y in range(plane.shape[1] + 1):
        runs = set()
        if y < plane.shape[1]:
            col = plane[:, y]
            edges = np.r_[0, np.flatnonzero(col[1:] != col[:-1]) + 1, len(col)]
            runs = {(int(col[a]), int(a), int(b)) for a,b in zip(edges, edges[1:]) if col[a]}
        for run in active.keys() - runs:
            yield (*run, active.pop(run), y)
        for run in runs - active.keys():
            active[run] = y


def cuboid_ranges(labels, limit=4096):
    """Return (label, x0,x1, y0,y1, z0,z1), exclusive upper integer faces."""
    if not isinstance(labels, np.ndarray) or labels.ndim != 3 or labels.dtype.kind not in 'ui':
        raise ValueError('A 3D nonnegative integer object label grid is required.')
    if not all(labels.shape) or int(labels.min()) < 0:
        raise ValueError('Object labels must cover a nonempty nonnegative grid.')
    blocks = []
    first = 0
    for z in range(1, labels.shape[2] + 1):
        if z < labels.shape[2] and np.array_equal(labels[:, :, first], labels[:, :, z]):
            continue
        for rectangle in _xy_rectangles(labels[:, :, first]):
            blocks.append((*rectangle, first, z))
            if len(blocks) > limit:
                raise ValueError(f'This labelled design exceeds the local limit of {limit} native material cuboids.')
        first = z
    return sorted(blocks)


def native_medium(mp, material):
    if material.get('model')=='uniaxial':
        from .geometry_draft import uniaxial_tensor
        e=uniaxial_tensor(material)
        return mp.Medium(epsilon_diag=mp.Vector3(e[0][0],e[1][1],e[2][2]),
                         epsilon_offdiag=mp.Vector3(e[0][1],e[0][2],e[1][2]))
    return mp.Medium(epsilon=material['epsilon_inf'], E_susceptibilities=[
        mp.LorentzianSusceptibility(frequency=p['resonance_per_um'], gamma=p['gamma_per_um'],
                                    sigma=p['delta_epsilon']) for p in material['poles']])


def native_cuboids(mp, ranges, shape, resolution, media, *, half_open=False):
    geometry = []
    # Shared mathematically coplanar faces can differ by a few floating-point ulps
    # when Meep reconstructs centre ± size/2. Close microscopic internal cracks
    # using 1e-10 grid cells of total width, far below cell-centre resolution.
    # Retain the exact analytic boundaries for a single isolated cuboid.
    # With half-open voxels, integer Yee coordinates on a shared face belong
    # to the higher-index cell. A translation far below the lattice spacing resolves
    # libctl face ties consistently; the physical cell counts and sizes are fixed.
    shift = -1e-7 if half_open else 0.
    padding = 1e-10 if len(ranges)>1 and not half_open else 0.
    for label, x0, x1, y0, y1, z0, z1 in ranges:
        intervals = ((x0,x1), (y0,y1), (z0,z1))
        center = mp.Vector3(*(((a+b-n)*.5+shift)/resolution for (a,b),n in zip(intervals,shape)))
        size = mp.Vector3(*((b-a+padding)/resolution for a,b in intervals))
        geometry.append(mp.Block(center=center, size=size, material=media[label]))
    return geometry
