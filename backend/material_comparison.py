"""Test two independent optical-constant measurements at exactly shared wavelengths."""
import hashlib
import json
import cmath
import math
from collections.abc import Mapping
from numbers import Real


# Five original ISFH values (nm, cm^-1, expanded relative % for k=2, K^-1).
ISFH_SERIES = ((800,827.10,6.5,.004636), (810,754.63,6.0,.004774),
               (820,687.13,5.5,.004925), (830,624.30,5.1,.005138), (840,565.87,4.6,.005314))
# Selected propagated k error limits from Jellison (1992), Table 1, pp. 43–44.
# At 800 nm the original oxide correction was anchored to earlier absorption data.
JELLISON_K_LIMITS = {800: 0.001, 810: 0.001, 820: 0.001, 830: 0.001, 840: 0.003}
JELLISON_TRANSCRIPTION = "https://github.com/LupoLab/optmat/blob/ce855a6e8d730876b05478941885c9011f7fd0bf/src/optmat/data/values/absorption/Si/jellison_1992__k_100.csv"
SCHINKE_ID = "a99ec1acb6992702ce504aef21359fc09159d3e23a9d051d08937a5249e1c09f"
JELLISON_ID = "13e8b383feca15f0db2bf648e2dc1976b067725dc675669530dac458f7913e1a"


def _optical_identity(source, samples):
    if source.get("source") not in ("https://doi.org/10.1063/1.4923379",
                                    "https://www.sciencedirect.com/science/article/pii/092534679290015F"):
        return None
    data = [source.get("source"), [[w,z.real,z.imag] for w,z in sorted(samples.items())]]
    return hashlib.sha256(json.dumps(data,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def _oxide_model_ratio(index, wavelength_nm, depth_nm, incidence_deg):
    """Tangential Fresnel amplitudes for Jellison Eq. 4, with exp(-i omega t)."""
    sin2 = math.sin(math.radians(incidence_deg))**2
    oxide2 = 1 + 2 / (1 - (92.27/wavelength_nm)**2)
    dielectric = (1., oxide2, index**2)
    normal = tuple(cmath.sqrt(eps-sin2) for eps in dielectric)
    travel = cmath.exp(4j*math.pi*normal[1]*depth_nm/wavelength_nm)
    def reflected(surface):
        air, film, wafer = surface
        a, b = (air-film)/(air+film), (film-wafer)/(film+wafer)
        return (a+b*travel)/(1+a*b*travel)
    return -reflected([eps/q for eps,q in zip(dielectric,normal)])/reflected(normal)


def _oxide_sensitivity(index, wavelength_nm, target):
    """Infer local changes in n+ik at fixed synthetic rho; raw measurements are unavailable."""
    nominal_depth, nominal_angle = .77, 67.24
    rho = _oxide_model_ratio(index,wavelength_nm,nominal_depth,nominal_angle)

    def inferred(depth,angle):
        trial = index
        for _ in range(12):
            def forward(n):
                return _oxide_model_ratio(n,wavelength_nm,depth,angle)
            residual = forward(trial)-rho
            if abs(residual)<1e-14:
                return trial.imag
            derivative = (forward(trial+1e-5)-forward(trial-1e-5))/(2e-5)
            if abs(derivative)<1e-10:
                break
            trial -= residual/derivative
        raise ValueError("The native-oxide sensitivity inversion did not converge.")

    corners = [inferred(nominal_depth+d,nominal_angle+a) for d in (-.02,.02) for a in (-.02,.02)]
    # Local bisection about the registered thickness at the published incidence angle.
    low,high = nominal_depth-.12,nominal_depth+.12
    if not inferred(low,nominal_angle)>=target>=inferred(high,nominal_angle):
        raise ValueError("The requested extinction is outside the local oxide-thickness range.")
    for _ in range(40):
        middle=(low+high)/2
        if inferred(middle,nominal_angle)>target:
            low=middle
        else:
            high=middle
    return dict(recovered_k_range=[min(corners),max(corners)],target_k=target,
                thickness_change_to_temperature_upper_nm=(low+high)/2-nominal_depth)


def _published_uncertainty(schinke, jellison, side):
    rows = []
    for nm, alpha, relative_uncertainty, coefficient in ISFH_SERIES:
        wavelength = nm / 1000
        measured = alpha * nm * 1e-7 / (4 * math.pi)
        uncertainty = relative_uncertainty / 100
        lower, upper = measured * (1-uncertainty), measured * (1+uncertainty)
        temperatures = [measured * (t/295)**(coefficient*295) for t in (293,303)]
        envelope = [temperatures[0]*(1-uncertainty), temperatures[1]*(1+uncertainty)]
        observed = jellison[wavelength].imag
        def distance(lo, hi):
            return max(0., lo-observed, observed-hi)
        error_limit = JELLISON_K_LIMITS[nm]
        jellison_bounds = [observed-error_limit, observed+error_limit]

        def interval_gap(first, second):
            return max(0., first[0]-second[1], second[0]-first[1])

        rows.append(dict(oxide_sensitivity=_oxide_sensitivity(jellison[wavelength],nm,envelope[1]),
                         jellison_propagated_k_limit=error_limit,
                         jellison_k_interval=jellison_bounds,
                         independent_of_oxide_calibration=(nm != 800),
                         gap_between_reported_limits_295K=interval_gap([lower,upper],jellison_bounds),
                         gap_under_temperature_sensitivity=interval_gap(envelope,jellison_bounds),
                         wavelength_nm=nm, alpha_cm_inverse=alpha, expanded_uncertainty_percent=relative_uncertainty,
                         temperature_coefficient_per_K=coefficient, schinke_k_from_alpha=measured,
                         schinke_transcribed_k=schinke[wavelength].imag, jellison_central_k=observed,
                         schinke_k_interval_295K=[lower,upper], conditional_k_envelope_293_to_303K=envelope,
                         minimum_jellison_halfwidth_for_overlap_295K=distance(lower,upper),
                         minimum_jellison_halfwidth_for_overlap_293_to_303K=distance(*envelope)))
    independent = [r for r in rows if r["independent_of_oxide_calibration"]]
    return dict(jellison_transcription=JELLISON_TRANSCRIPTION,
                jellison_transcription_sha256="ee9d64f6f801b2786657075d6d12e1b4e8acb094b657ea46132b60a2870aed9b",
                independent_wavelengths=len(independent),
                independent_with_overlapping_limits_295K=sum(r["gap_between_reported_limits_295K"]==0 for r in independent),
                schinke_table_side=side, temperature_K=295, coverage_factor=2, temperature_sensitivity_K=[293,303],
                source="https://isfh.de/en/datensaetze", article="https://doi.org/10.1063/1.4923379",
                archive_sha256="6ccc2bf1e94d85330e1d9873b452d7f13b392743257dc0664a8a9bacfec62ecd",
                jellison_source="https://doi.org/10.1016/0925-3467(92)90015-F", rows=rows,
                scope="The 295 K interval uses the published expanded uncertainty. The separate temperature envelope holds that relative uncertainty fixed. Jellison Table 1 supplies propagated error limits with unspecified coverage. At 800 nm the oxide calibration was anchored to prior data. Interval overlap does not assign a common statistical coverage.")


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
    result=dict(schema='isophotonix-measured-material-comparison-v1',left=left.get('name'),right=right.get('name'),
                thickness_um=thickness_um,max_abs_n=max_abs_n,max_abs_k=max_abs_k,max_relative_k=max_relative_k,
                relative_k_floor=1e-4,reporting_step_k=[k_step_left,k_step_right],rows=rows)
    identities=(_optical_identity(left,a),_optical_identity(right,b))
    if identities==(SCHINKE_ID,JELLISON_ID):
        result['published_uncertainty']=_published_uncertainty(a,b,'first')
    elif identities==(JELLISON_ID,SCHINKE_ID):
        result['published_uncertainty']=_published_uncertainty(b,a,'second')
    return result
