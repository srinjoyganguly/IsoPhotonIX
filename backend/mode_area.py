"""Physical transverse quadrature for the unweighted electric-field effective area."""
import numpy as np


def dual_widths(coordinates_um, limits_um):
    """Voronoi cell widths on a nonuniform axis, clipped at the physical aperture faces."""
    nodes=np.asarray(coordinates_um,dtype=np.float64)
    limits=np.asarray(limits_um,dtype=np.float64)
    if (nodes.ndim!=1 or nodes.size<2 or not np.isfinite(nodes).all() or np.any(np.diff(nodes)<=0)
            or limits.shape!=(2,) or not np.isfinite(limits).all() or limits[1]<=limits[0]):
        raise ValueError('Choose increasing nonuniform sample coordinates and ordered physical aperture limits in micrometres.')
    if limits[0]<nodes[0]-(nodes[1]-nodes[0])/2-1e-12 or limits[1]>nodes[-1]+(nodes[-1]-nodes[-2])/2+1e-12:
        raise ValueError('The aperture extends past the outer half-cells of the sampled field.')
    middles=nodes[:-1]+np.diff(nodes)/2
    return np.diff(np.clip(np.r_[min(limits[0],nodes[0]),middles,max(limits[1],nodes[-1])],*limits))


def electric_mode_area(electric, cell_area_um2):
    """Return (∫|E|² dA)²/∫|E|⁴ dA for colocated (Ex,Ey,Ez), with leading axes preserved.

    electric has shape (...,3,Ny,Nz). The (Ny,Nz) nonnegative cell area includes each
    physical cell exactly once. The projection is a transverse plane normal to the mode axis.
    """
    field=np.asarray(electric)
    w=np.asarray(cell_area_um2,dtype=np.float64)
    if (field.ndim<3 or field.shape[-3]!=3 or w.ndim!=2 or field.shape[-2:]!=w.shape or
            field.dtype.kind not in 'fci' or not np.isfinite(field).all() or not np.isfinite(w).all()
            or np.any(w<0) or not np.any(w>0)):
        raise ValueError('Supply three finite colocated electric components and matching positive-area quadrature.')
    # Excluding cells with zero weight before scaling also protects a weak field on a cropped aperture.
    f = np.where(w > 0, field, 0).astype(np.complex128, copy=False)
    scale=np.maximum(np.max(abs(f.real),axis=(-3,-2,-1),keepdims=True),np.max(abs(f.imag),axis=(-3,-2,-1),keepdims=True))
    if np.any(scale==0):
        raise ValueError('A zero electric field has no defined mode area.')
    normalized=f/scale
    intensity=np.sum(normalized.real**2+normalized.imag**2,axis=-3)
    energy=np.sum(intensity*w,axis=(-2,-1))
    fourth=np.sum(intensity**2*w,axis=(-2,-1))
    if np.any(fourth<=0):
        raise ValueError('The field has no sampled intensity on the physical integration aperture.')
    return energy**2/fourth
