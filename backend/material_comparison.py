"""Test two independent optical-constant measurements at exactly shared wavelengths."""
import hashlib
import json
import cmath
import csv
from io import StringIO
import math
from collections.abc import Mapping
from fractions import Fraction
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
JELLISON_FULL_ID = "fc704e2948d5a77c53ad195398f22b56bae5d01bb950f3f424f87fd01ef1ff0c"


def _optical_identity(source, samples):
    if source.get("source") not in ("https://doi.org/10.1063/1.4923379",
                                    "https://www.sciencedirect.com/science/article/pii/092534679290015F"):
        return None
    data = [source.get("source"), [[w,z.real,z.imag] for w,z in sorted(samples.items())]]
    identity = hashlib.sha256(json.dumps(data,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    # Require an unchanged complete numerical grid. Optional provenance must
    # agree with the source, including the absence of a measured Jellison T.
    if identity in (JELLISON_ID, JELLISON_FULL_ID):
        temperature = None
        digest = '7f8217eeaac5ec7f79590a6471fc9fa4d0863f34bdbc61e4ed4666f5fa04be8a'
        path = 'Jellison.yml'
    elif identity == SCHINKE_ID:
        temperature = 295
        digest = '24d4d9e669629b0d0f6ada5fb7ea332cf9199d5c928c74b1b524ca3974fbdcb3'
        path = 'Schinke.yml'
    else:
        return None
    url = ('https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/'
           'e6d15e364f70de1cad8a96a20f75689f2fba8b21/database/data/main/Si/nk/'+path)
    if (source.get('temperature_K') not in (None,temperature)
            or source.get('room_temperature_reported',True) is not True
            or source.get('data_license','CC0-1.0') != 'CC0-1.0'
            or source.get('transcription_sha256') not in (None,digest)
            or source.get('transcription') not in (None,url)):
        return None
    return identity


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


def _finite(value):
    try:
        return isinstance(value,Real) and not isinstance(value,bool) and math.isfinite(value)
    except OverflowError:
        return False


def _samples(table):
    if not isinstance(table, Mapping):
        raise ValueError('Supply a table of wavelength_um, n, and k arrays.')
    a = [table.get(k) for k in ('wavelength_um','n','k')]
    if (not all(isinstance(v,(list,tuple)) for v in a) or not 1 <= len(a[0]) <= 4096 or
            any(len(v)!=len(a[0]) for v in a) or
            any(not _finite(x) for v in a for x in v)):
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
    if not denominator or not math.isfinite(abs(denominator)):
        raise ValueError("The coherent film response is numerically unresolved.")
    reflected = r*(1-propagation**2)/denominator
    transmitted = (1-r*r)*propagation/denominator
    R,T = abs(reflected)**2,abs(transmitted)**2
    if not math.isfinite(R+T):
        raise ValueError("The coherent powers could not be evaluated.")
    return {'R':R, 'T':T, 'A':1-R-T}


def _interval(k, half_step, absolute, relative):
    lo,hi = max(0.,k-half_step),k+half_step
    def tolerance(v):
        return absolute if v<=1e-4 else min(absolute,relative*v)
    # The gate switches at the relative-error floor. Check both one-sided limits.
    points=[lo,hi]
    if lo <= 1e-4 < hi:points.extend([1e-4,math.nextafter(1e-4,math.inf)])
    return [max(0.,min(v-tolerance(v) for v in points)),max(v+tolerance(v) for v in points)]


def _fraction(value):
    """Use the decimal spelling of an input to decide inclusive contact."""
    return Fraction(str(value))


def _bins(k, step):
    value, radius = _fraction(k), _fraction(step)/2
    return max(0, value-radius), value+radius


def _windows(intervals, absolute, relative, *, throughout):
    """Allowed predictions for every value of k, or for some admissible value."""
    floor = Fraction(1,10000)
    absolute, relative = _fraction(absolute), _fraction(relative)

    def limits(pair):
        lo, hi = pair
        # The absolute test is always active. There is a downward jump in
        # tolerance immediately above the relative floor. Keep both limits.
        points = [(v, absolute if v <= floor else min(absolute,relative*v)) for v in pair]
        if lo <= floor < hi:
            points.extend([(floor,absolute), (floor,min(absolute,relative*floor))])
        lower, upper = (max,min) if throughout else (min,max)
        return max(0,lower(v-tol for v,tol in points)), upper(v+tol for v,tol in points)

    def interval(pair):
        return list(map(float,pair)) if pair[0]<=pair[1] else None

    sides = list(map(limits,intervals))
    a,b = max(v[0] for v in sides), min(v[1] for v in sides)
    return dict(source_intervals=list(map(interval,sides)),joint_interval=interval((a,b)),
                infeasible_gap=float(max(0,a-b)))


def _transmission(wavelength, thickness, pair):
    """Internal intensity ratio after one pass, excluding both interfaces."""
    return [math.exp(-4*math.pi*float(k)*thickness/wavelength) for k in reversed(pair)]


def _curvature(n, lo, hi, phase):
    """Upper bounds for |R''|, |T''| and |A''| with respect to k.

    A tuple bounds the magnitudes of a quantity and its first two derivatives.
    For a=(1-z)/(1+z), z=n+ik, |a| increases with k. Its derivative magnitudes
    are largest at lo. For p=exp(i phase z), attenuation is weakest at lo.
    """
    base = math.hypot(1+n,lo)
    a = math.hypot(1-n,hi)/math.hypot(1+n,hi), 2/base**2, 4/base**3
    p = math.exp(-phase*lo)
    travel = p,p*phase,p*phase*phase

    def square(v):
        return v[0]**2,2*v[0]*v[1],2*(v[1]**2+v[0]*v[2])

    a2,p2 = square(a),square(travel)
    # Common denominator D=1-a²p². Reverse triangle inequality for |D|.
    low = 1-a2[0]*p2[0]
    d1 = a2[1]*p2[0]+a2[0]*p2[1]
    d2 = a2[2]*p2[0]+2*a2[1]*p2[1]+a2[0]*p2[2]
    if not low > 0:
        raise ValueError("The coherent film denominator could not be bounded.")

    def bound(u,v):
        # Both amplitudes satisfy D F = u(1-v). Differentiate twice and
        # use passivity in equal lossless half-spaces, |F| <= 1.
        f0 = min(1.,u[0]*(1+v[0])/low)
        f1 = (u[1]*(1+v[0])+u[0]*v[1]+d1*f0)/low
        f2 = (u[2]*(1+v[0])+2*u[1]*v[1]+u[0]*v[2]+2*d1*f1+d2*f0)/low
        return 2*(f1**2+f0*f2)

    r,t = bound(a,p2),bound(travel,a2)
    return {'R':r,'T':t,'A':r+t}


def _enclose(n, bounds, wave, thickness):
    """Fixed-n, fixed-thickness numerical bounds, including possible interior extrema."""
    lo,hi = bounds
    phase = 2*math.pi*thickness/wave
    if not math.isfinite(phase):
        raise ValueError('Choose a finite optical thickness.')
    curvature = _curvature(n,lo,hi,phase)
    # A function with |F''| <= M differs from the line between two
    # samples by at most M times their separation squared divided by eight.
    count = min(4096,max(1,math.ceil((hi-lo)*math.sqrt(curvature['A']/(8*1e-5)))))
    step = (hi-lo)/count
    samples = [film_flux(complex(n,lo+j*step if j<count else hi),wave,thickness)
               for j in range(count+1)]
    pad = {k:v*step**2/8+2e-12 for k,v in curvature.items()}
    def limits(key):
        values = [row[key] for row in samples]
        return [max(0.,min(values)-pad[key]), min(1.,max(values)+pad[key])]
    lower,upper = _transmission(wave,thickness,bounds)
    pad['internal_power'] = 2e-12
    return dict(n=n,k_interval=bounds,subintervals=count,padding=pad,
                internal_power=[max(0.,lower-2e-12),min(1.,upper+2e-12)],
                **{k:limits(k) for k in curvature})


def _reported_bounds(source, schinke, jellison, thickness, absolute, relative):
    def gap(a,b):
        return max(0.,a[0]-b[1],b[0]-a[1])

    def outcome(a,b):
        pairs = [tuple(map(_fraction,s['k_interval'])) for s in (a,b)]
        return dict(possible_k=_windows(pairs,absolute,relative,throughout=False),
                    robust_k=_windows(pairs,absolute,relative,throughout=True),
                    minimum_power_gaps={k:gap(a[k],b[k]) for k in ('R','T','A','internal_power')})

    rows = []
    for measurement in source['rows']:
        w = measurement['wavelength_nm']/1000
        j = _enclose(jellison[w].real,measurement['jellison_k_interval'],w,thickness)
        s = _enclose(schinke[w].real,measurement['schinke_k_interval_295K'],w,thickness)
        h = _enclose(schinke[w].real,measurement['conditional_k_envelope_293_to_303K'],w,thickness)
        rows.append(dict(wavelength_nm=measurement['wavelength_nm'],jellison=j,schinke_295K=s,
                         schinke_temperature_envelope=h,at_295K=outcome(s,j),temperature_envelope=outcome(h,j),
                         independent_of_oxide_calibration=measurement['independent_of_oxide_calibration']))
    return dict(rows=rows,source_order=['Schinke','Jellison'],
                scope='Conditional air/film/air power intervals. Hold each real index and thickness fixed. '
                      'Numerical interpolation bounds include a floating-point allowance. '
                      'Internal power is the intensity ratio without interfaces. '
                      'Possible permits some value per source, robust requires all values of both. '
                      'Use the reported uncertainty conventions separately. The envelope varies Schinke only.')


def compare_optical_tables(left, right, *, thickness_um=1., k_step_left=0., k_step_right=0.,
                           max_abs_k=.0005, max_relative_k=.15, max_abs_n=.01):
    """Compare measurements without interpolation or fitting. Reporting steps are rounding increments."""
    try:
        return _compare(left,right,thickness_um,k_step_left,k_step_right,max_abs_k,max_relative_k,max_abs_n)
    except ArithmeticError as exc:
        raise ValueError('The optical comparison exceeds the numerical range.') from exc


def _compare(left,right,thickness_um,k_step_left,k_step_right,max_abs_k,max_relative_k,max_abs_n):
    settings=(thickness_um,k_step_left,k_step_right,max_abs_k,max_relative_k,max_abs_n)
    if not all(map(_finite,settings)):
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
        centres = [_bins(v.imag,0.) for v in (x,y)]
        bins = [_bins(x.imag,k_step_left),_bins(y.imag,k_step_right)]
        def assess(intervals,pairs):
            lo,hi=max(p[0] for p in intervals),min(p[1] for p in intervals)
            # Preserve v1 floating-point outputs unless rounding changes
            # the pass/fail decision or the branch at the relative floor.
            decision = _windows(pairs,max_abs_k,max_relative_k,throughout=False)
            drift = any(not math.isclose(a,b,rel_tol=1e-14,abs_tol=1e-18)
                        for old,new in zip(intervals,decision['source_intervals']) for a,b in zip(old,new))
            if drift or (lo<=hi) != (decision['joint_interval'] is not None):
                return decision
            return dict(source_intervals=intervals,joint_interval=[lo,hi] if lo<=hi else None,
                        infeasible_gap=max(0.,lo-hi))
        rows.append(dict(wavelength_um=w,delta_n_right_minus_left=y.real-x.real,delta_k_right_minus_left=y.imag-x.imag,
                         common_n_within_absolute_limit=abs(_fraction(y.real)-_fraction(x.real))<=2*_fraction(max_abs_n),
                         minimum_worst_absolute_k_error=abs(y.imag-x.imag)/2,
                         rounded_minimum_worst_absolute_k_error=max(0.,abs(y.imag-x.imag)-(k_step_left+k_step_right)/2)/2,
                         exact_k=assess(exact,centres),rounded_k=assess(expanded,bins),
                         robust_k=_windows(bins,max_abs_k,max_relative_k,throughout=True),
                         true_k_intervals=[list(map(float,pair)) for pair in bins],
                         internal_power=[_transmission(w,thickness_um,pair) for pair in bins],
                         film_flux_left=film_flux(x,w,thickness_um),film_flux_right=film_flux(y,w,thickness_um)))
    result=dict(schema='isophotonix-measured-material-comparison-v1',left=left.get('name'),right=right.get('name'),
                thickness_um=thickness_um,max_abs_n=max_abs_n,max_abs_k=max_abs_k,max_relative_k=max_relative_k,
                relative_k_floor=1e-4,reporting_step_k=[k_step_left,k_step_right],rows=rows)
    identities=(_optical_identity(left,a),_optical_identity(right,b))
    if SCHINKE_ID in identities and any(v in (JELLISON_ID,JELLISON_FULL_ID) for v in identities):
        s,j,side = (a,b,'first') if identities[0]==SCHINKE_ID else (b,a,'second')
        source = result['published_uncertainty'] = _published_uncertainty(s,j,side)
        result['published_bounds'] = _reported_bounds(source,s,j,thickness_um,max_abs_k,max_relative_k)
    return result


def comparison_csv(report):
    """Numeric comparisons ready to plot. Empty limits indicate no feasible interval."""
    def write(columns, rows):
        stream = StringIO(newline='')
        csvout = csv.writer(stream,lineterminator='\n')
        csvout.writerow(columns)
        csvout.writerows(rows)
        return stream.getvalue().encode()

    def pair_names(labels):
        return [f'{label}_{end}' for label in labels for end in ('min','max')]

    def decision(x):
        pair = x['joint_interval']
        return [*(pair or ('','')),x['infeasible_gap']]

    labels = ('exact_k','rounded_k','robust_k')
    header = ['wavelength_um','thickness_um']
    header += pair_names(('left_k','right_k','left_internal_power','right_internal_power'))
    for key in labels:
        header.extend([*pair_names([key]),key+'_gap'])
    rows = []
    for row in report['rows']:
        line = [row['wavelength_um'],report['thickness_um']]
        for pair in row['true_k_intervals']+row['internal_power']:
            line.extend(pair)
        for key in labels:
            line.extend(decision(row[key]))
        rows.append(line)
    rounding = write(header,rows)

    channels = ('R','T','A','internal_power')
    header = ['wavelength_nm','thickness_um','independent_of_oxide_calibration','schinke_condition']
    for source in ('schinke','jellison'):
        header.append(source+'_n')
        header.extend(pair_names([source+'_'+key for key in ('k',*channels)]))
    header.extend('minimum_gap_'+key for key in channels)
    for key in ('possible_k','robust_k'):
        header.extend([*pair_names([key]),key+'_gap'])
    rows = []
    for row in report.get('published_bounds',{}).get('rows',[]):
        for condition,source in (('at_295K','schinke_295K'),('temperature_envelope','schinke_temperature_envelope')):
            line = [row['wavelength_nm'],report['thickness_um'],row['independent_of_oxide_calibration'],condition]
            for record in (row[source],row['jellison']):
                line.extend([record['n'],*record['k_interval']])
                for key in channels:
                    line.extend(record[key])
            values = row[condition]
            line.extend(values['minimum_power_gaps'][key] for key in channels)
            for key in ('possible_k','robust_k'):
                line.extend(decision(values[key]))
            rows.append(line)
    return {'rounding.csv':rounding,'silicon-power.csv':write(header,rows)}
