"""Exact area of annular-sector teeth and nonlinear focusing taper on rectilinear Yee faces."""
import numpy as np

from scripts.lumerical_grating3d import model


def sector_integral(radius, angle, x, y):
    """Area of 0 <= x' <= x and 0 <= y' <= y inside a circular wedge, signed for y < 0."""
    x = np.clip(np.asarray(x, dtype=float)[:, None], 0., radius)
    ymax = np.abs(np.asarray(y, dtype=float))[None, :]
    peak_x = radius * np.cos(angle)
    slope = np.tan(angle)
    ascending = np.minimum(x, peak_x)
    below = np.minimum(ascending, ymax / slope)
    left_area = .5 * slope * below**2 + ymax * (ascending - below)
    cross_x = np.sqrt(np.maximum(0., radius**2 - np.minimum(ymax, radius)**2))
    switch = np.maximum(peak_x, cross_x)
    horizontal_area = ymax * np.maximum(0., np.minimum(x, cross_x) - peak_x)
    def primitive(t):
        return .5 * (t * np.sqrt(np.maximum(0., (radius-t)*(radius+t))) + radius**2*np.arcsin(t/radius))
    # Limit the integral before evaluating so the sqrt branch vanishes identically below switch.
    circular_area = primitive(np.maximum(x, switch)) - primitive(switch)
    return np.sign(y)[None, :] * (left_area + horizontal_area + circular_area)


def taper_integral(length, narrow, wide, exponent, x, y):
    x = np.clip(np.asarray(x, dtype=float)[:, None], 0., length)
    ymax = np.abs(np.asarray(y, dtype=float))[None, :]
    cross = length * (1 - np.clip((wide-ymax)/(wide-narrow), 0., 1.)**(1/exponent))
    first = np.minimum(x, cross)
    primitive = wide*first + (wide-narrow)*length/(exponent+1) * np.expm1((exponent+1)*np.log1p(-np.minimum(first/length,1.-np.finfo(float).eps)))
    return np.sign(y)[None, :] * (primitive + ymax*(x-first))


def coverage(m, xl, xr, yl, yr):
    """Area normalized on each actual electric control volume, evaluated in physical micrometres."""
    radius = m["radius"]
    xx = [np.asarray(v) + radius for v in (xl,xr)]
    yy = [np.asarray(v) for v in (yl,yr)]
    angle = np.arcsin(m["width"]/(2*radius))
    entry = radius*np.cos(angle)
    extent = m["teeth"]*m["period"] + m["period"]*(1-m["fill"])
    if np.any(xx[1] <= xx[0]) or np.any(yy[1] <= yy[0]):
        raise ValueError("A Yee control volume has no area.")
    sizes = (xx[1]-xx[0])[:,None]*(yy[1]-yy[0])[None,:]
    joined_x = np.r_[xx[0],xx[1]]
    joined_y = np.r_[yy[0],yy[1]]
    nx,ny=len(xl),len(yl)
    def differences(primitive):
        return (primitive[nx:,ny:] - primitive[:nx,ny:]) - (primitive[nx:,:ny] - primitive[:nx,:ny])
    guide_x=np.maximum(0., np.minimum(xx[1],0.)-xx[0])
    half=m["guide_width"]/2
    guide_y=np.maximum(0., np.minimum(yy[1],half)-np.maximum(yy[0],-half))
    solid=guide_x[:,None]*guide_y[None,:]
    solid+=differences(taper_integral(entry,half,m["width"]/2,m["taper_exponent"],joined_x,joined_y))
    outer_x=np.maximum(joined_x,entry)
    def disk(r):
        return differences(sector_integral(r,angle,outer_x,joined_y))
    last=radius+extent
    outer=disk(last+m["output_extension"])
    base=solid+outer
    top=solid+disk(radius)+outer-disk(last)
    for index in range(m["teeth"]):
        lo=radius+(index+1-m["fill"])*m["period"]
        hi=radius+(index+1)*m["period"]
        if lo <= np.hypot(max(0.,xx[1].max()),np.max(abs(joined_y))) and hi >= max(0.,xx[0].min()):
            top += disk(hi)-disk(lo)
    base,top=base/sizes,top/sizes
    eps=1e-7
    if (min(base.min(),top.min()) < -eps or max(base.max(),top.max()) > 1+eps or np.max(top-base)>eps):
        raise ValueError("Analytic focusing-grating silicon area did not satisfy physical bounds.")
    return np.clip(base,0.,1.),np.minimum(np.clip(top,0.,1.),np.clip(base,0.,1.))


def materials(m, axes, component, reference):
    """Staggered inverse permittivities of the full fiber reference or the oxide-polished etched device.

    Transverse fiber material uses exact circular-segment sections in each horizontal rectangle at the
    z centroid of the staggered control volume. Dielectric layering in z uses arithmetic (Ex,Ey)
    or harmonic (Ez) mixing. The tilted 3D fiber boundary error can be measured by local refinement.
    """
    from scripts.measure_rectilinear_tooth import fraction, footprints
    xl,xr=footprints(axes[0],component!=0)
    yl,yr=footprints(axes[1],component!=1)
    zl,zr=footprints(axes[2],component!=2)
    theta=np.deg2rad(m["angle_deg"]); cs=np.cos(theta)
    size=(xr-xl)[:,None]*(yr-yl)[None,:]
    si,ox=m["n_si"]**2,m["n_oxide"]**2
    if not reference:
        base,top=coverage(m,xl,xr,yl,yr)
    # Integrate true elliptical slices by rescaling x, then integrating both x quadrants of a disk.
    def disk(r, xc):
        def cumulative(x,y):
            centered=(x-xc)*cs
            return np.sign(centered)[:,None]*sector_integral(r,np.pi/2-np.finfo(float).eps,np.abs(centered),y)/cs
        area=cumulative(xr,yr)-cumulative(xl,yr)-cumulative(xr,yl)+cumulative(xl,yl)
        return np.clip(area/size,0.,1.)
    for z0,z1 in zip(zl,zr,strict=True):
        xc=m["fiber_center_x"] + .5*(z0+z1)*np.tan(theta)
        core=disk(m["fiber_radius"],xc)
        clad=disk(m["fiber_cladding_radius"],xc)
        fiber=1.+clad*(m["fiber_clad_n"]**2-1.)+core*(m["fiber_core_n"]**2-m["fiber_clad_n"]**2)
        if reference:
            yield np.asarray(1/fiber,dtype=np.float32)
            continue
        above=float(fraction(z0,z1,m["oxide_top"],np.inf))
        below=float(fraction(z0,z1,-np.inf,-m["oxide_bottom"]))
        film=float(fraction(z0,z1,0.,m["height"]-m["etch"]))
        tooth=float(fraction(z0,z1,m["height"]-m["etch"],m["height"]))
        if component==2:
            background=1/((1-above-below)/ox+above/fiber+below/si)
            residual=1/((1-film)/ox+film/si)
            full=1/((1-film-tooth)/ox+(film+tooth)/si)
        else:
            background=ox+above*(fiber-ox)+below*(si-ox)
            residual=ox+film*(si-ox); full=ox+(film+tooth)*(si-ox)
        yield np.asarray(1/(background+(base-top)*(residual-ox)+top*(full-ox)),dtype=np.float32)
