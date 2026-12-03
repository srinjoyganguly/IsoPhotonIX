"""Inspect the Fourier sample counts used by Meep 1.35 for a centered, transverse port."""
import math
from numbers import Real


def _smooth(n):
    for factor in (2, 3, 5, 7):
        while n % factor == 0:
            n //= factor
    return n == 1


def _axis(width, mesh):
    cells = width*mesh
    if not math.isfinite(cells) or not 2 <= cells <= 16_384:
        raise ValueError("Each aperture must span 2 to 16,384 nominal grid cells.")
    proposed = math.floor(cells + .5)
    used = proposed
    while not _smooth(used):
        used += 1
    # An even count permits a centered aperture with both edges on the native grid.
    nearest = round(cells)
    nominal = nearest if abs(cells-nearest) < 1e-10 else cells
    lower = 2*math.floor(nominal/2)
    upper = 2*math.ceil(nominal/2)
    while not _smooth(lower):
        lower -= 2
    while not _smooth(upper):
        upper += 2
    return dict(requested_um=width, nominal_cells=cells, rounded_cells=proposed, meep_fourier_cells=used,
                effective_fourier_cells_per_um=used/width, nominal_spacing_preserved=abs(cells-used)<1e-10,
                centered_even_grid=(abs(cells-used)<1e-10 and used%2==0),
                smaller_or_equal=dict(cells=lower,aperture_um=lower/mesh),
                larger_or_equal=dict(cells=upper,aperture_um=upper/mesh))


def port_sampling(resolution, aperture_um):
    """Two-axis diagnostic with native and mode resolution equal in an isotropic grid."""
    if (not isinstance(resolution,Real) or isinstance(resolution,bool) or not math.isfinite(resolution)
            or resolution <= 0 or not isinstance(aperture_um,(tuple,list)) or len(aperture_um)!=2):
        raise ValueError("Supply a positive finite resolution and two transverse aperture widths.")
    if any(not isinstance(w,Real) or isinstance(w,bool) or not math.isfinite(w) or w<=0 for w in aperture_um):
        raise ValueError("Aperture widths in micrometres must be positive and finite.")
    return dict(schema="isophotonix-native-port-grid-v1",resolution_cells_per_um=resolution,
                axes=[_axis(float(w),resolution) for w in aperture_um],
                solver_source="https://github.com/NanoComp/meep/blob/v1.35.0/src/mpb.cpp#L434-L439",
                scope="Meep 1.35 centered port with equal isotropic Yee and mode-solver resolutions. Test both aperture bounds for modal leakage and convergence before changing a simulation.")
