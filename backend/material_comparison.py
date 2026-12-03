"""Test two independent optical-constant measurements at exactly shared wavelengths."""
import cmath
import math
from collections.abc import Mapping
from numbers import Real


def _samples(table):
    if not isinstance(table, Mapping):
        raise ValueError('Supply a table of wavelength_um, n, and k arrays.')
    a = [table.get(k) for k in ('wavelength_um','n','k')]
    if (not all(isinstance(v,(list,tuple)) for v in a) or not 1 <= len(a[0]) <= 4096 or
            any(len(v)!=len(a[0]) for v in a) or
            any(isinstance(x,bool) or not isinstance(x,Real) or not math.isfinite(x) for v in a for x in v)):
        raise ValueError('Supply 1–4096 paired, finite optical samples.')
    rows = list(zip(*a))
    if any(w<=0 or n<=0 or k<0 for w,n,k in rows) or any(x>=y for x,y in zip(a[0],a[0][1:])):
        raise ValueError('Use increasing positive vacuum wavelengths and passive optical constants.')
    return {w:complex(n,k) for w,n,k in rows}


def film_flux(index, wavelength_um, thickness_um):
    """Normal-incidence coherent slab in air, exp(-i omega t), directed unit incident flux."""
    r = (1-index)/(1+index)
    propagation = cmath.exp(2j*math.pi*index*thickness_um/wavelength_um)
    denominator = 1-r*r*propagation**2
    reflected = r*(1-propagation**2)/denominator
    transmitted = (1-r*r)*propagation/denominator
    R,T = abs(reflected)**2,abs(transmitted)**2
    return {'R':R, 'T':T, 'A':1-R-T}


def _interval(k, half_step, absolute, relative):
    lo,hi = max(0.,k-half_step),k+half_step
    def tolerance(v):
        return absolute if v<=1e-4 else min(absolute,relative*v)
    # The gate switches at the relative-error floor. Check both one-sided limits.
    points=[lo,hi]
    if lo <= 1e-4 < hi:points.extend([1e-4,math.nextafter(1e-4,math.inf)])
    return [max(0.,min(v-tolerance(v) for v in points)),max(v+tolerance(v) for v in points)]


def compare_optical_tables(left, right, *, thickness_um=1., k_step_left=0., k_step_right=0.,
                           max_abs_k=.0005, max_relative_k=.15, max_abs_n=.01):
    """Compare measurements without interpolation or fitting. Reporting steps are rounding increments."""
    settings=(thickness_um,k_step_left,k_step_right,max_abs_k,max_relative_k,max_abs_n)
    if any(isinstance(x,bool) or not isinstance(x,Real) or not math.isfinite(x) for x in settings):
        raise ValueError('Choose finite positive thickness and tolerances and nonnegative reporting steps.')
    if min(thickness_um,max_abs_k,max_relative_k,max_abs_n)<=0 or min(k_step_left,k_step_right)<0:
        raise ValueError('Choose positive thickness and tolerances and nonnegative reporting steps.')
    a,b=_samples(left),_samples(right)
    common=sorted(a.keys() & b.keys())
    if not common:raise ValueError('The two tables have no identical vacuum wavelengths.')
    rows=[]
    for w in common:
        x,y=a[w],b[w]
        exact=[_interval(v.imag,0.,max_abs_k,max_relative_k) for v in (x,y)]
        expanded=[_interval(v.imag,step/2,max_abs_k,max_relative_k)
                  for v,step in ((x,k_step_left),(y,k_step_right))]
        def assess(intervals):
            lo,hi=max(p[0] for p in intervals),min(p[1] for p in intervals)
            return dict(source_intervals=intervals,joint_interval=[lo,hi] if lo<=hi else None,
                        infeasible_gap=max(0.,lo-hi))
        rows.append(dict(wavelength_um=w,delta_n_right_minus_left=y.real-x.real,delta_k_right_minus_left=y.imag-x.imag,
                         common_n_within_absolute_limit=abs(y.real-x.real)<=2*max_abs_n,
                         minimum_worst_absolute_k_error=abs(y.imag-x.imag)/2,
                         rounded_minimum_worst_absolute_k_error=max(0.,abs(y.imag-x.imag)-(k_step_left+k_step_right)/2)/2,
                         exact_k=assess(exact),rounded_k=assess(expanded),
                         film_flux_left=film_flux(x,w,thickness_um),film_flux_right=film_flux(y,w,thickness_um)))
    return dict(schema='isophotonix-measured-material-comparison-v1',left=left.get('name'),right=right.get('name'),
                thickness_um=thickness_um,max_abs_n=max_abs_n,max_abs_k=max_abs_k,max_relative_k=max_relative_k,
                relative_k_floor=1e-4,reporting_step_k=[k_step_left,k_step_right],rows=rows)
