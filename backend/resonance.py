"""Inspect measured optical-power extrema on their native spectral grid (standard library only)."""
from math import isfinite
from numbers import Real
from statistics import median

C_UM_THZ = 299.792458
SKIND = 'isophotonix-power-spectrum'
LIMIT = 16_385
MAX_FEATURES = 512
GATES = {'minimum_prominence': .01, 'minimum_spacings': 4.0,
         'minimum_spacings_each_side': 1.5, 'maximum_baseline_asymmetry': .25,
         'minimum_valley_fraction': .30, 'maximum_shoulder_distance_widths': 1.5}


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def normalize_spectrum(document):
    """Validate one JSON power trace, matching masks by index when reversing its coordinate."""
    if not isinstance(document, dict) or document.get('schema') != SKIND or type(document.get('schema_version')) is not int or document['schema_version'] != 1:
        raise ValueError('Expected a version 1 IsoPhotonIX power spectrum.')
    allowed = {'schema', 'schema_version', 'wavelength_um', 'frequency_thz', 'power', 'valid_bin', 'source'}
    if set(document) - allowed:
        raise ValueError('Unknown power-spectrum fields. Supply a single named, incident-normalized power trace.')
    keys = [k for k in ('wavelength_um', 'frequency_thz') if k in document]
    if len(keys) != 1:
        raise ValueError('Supply exactly one coordinate array: wavelength_um or frequency_thz.')
    raw = document[keys[0]]
    if not isinstance(raw, list) or not 3 <= len(raw) <= LIMIT or any(not _number(v) or v <= 0 for v in raw):
        raise ValueError(f'Provide 3–{LIMIT} positive finite coordinate samples.')
    if not (all(b > a for a, b in zip(raw, raw[1:])) or all(b < a for a, b in zip(raw, raw[1:]))):
        raise ValueError('Spectral coordinate samples must be strictly monotone and distinct.')
    waves = [float(v) if keys[0] == 'wavelength_um' else C_UM_THZ/v for v in raw]
    if any(not 1e-6 <= w <= 1e6 for w in waves):
        raise ValueError('Vacuum wavelengths must lie between 1e-6 and 1e6 µm.')
    n = len(waves)
    mask = document.get('valid_bin', [None] * n)
    if not isinstance(mask, list) or len(mask) != n or any(v is not None and type(v) is not bool for v in mask):
        raise ValueError('valid_bin must contain one true, false or null per sample.')
    power = document.get('power')
    if not isinstance(power, list) or len(power) != n:
        raise ValueError('Power and coordinate arrays must have the same length.')
    for p, m in zip(power, mask):
        if m is False and p is None:
            continue
        if not _number(p) or not 0 <= p <= 1e12:
            raise ValueError('Provide finite, nonnegative linear power; null is permitted only at a rejected bin.')
    source = document.get('source')
    if not isinstance(source, dict) or not isinstance(source.get('label'), str) or not source['label'].strip():
        raise ValueError('Include a source label describing the measured trace.')
    if len(source) > 16 or any(not isinstance(k, str) or len(k) > 64 or not isinstance(v, str) or len(v) > 1024 for k, v in source.items()):
        raise ValueError('Source metadata must be short, plain-text name/value pairs.')
    idx = list(range(n)) if waves[0] < waves[-1] else list(range(n - 1, -1, -1))
    x = [waves[i] for i in idx]
    if any(b <= a for a, b in zip(x, x[1:])):
        raise ValueError('Coordinate conversion cannot distinguish adjacent samples.')
    return {'schema': SKIND, 'schema_version': 1, 'wavelength_um': x, 'power': [None if power[i] is None else float(power[i]) for i in idx],
            'valid_bin': [mask[i] for i in idx], 'source': dict(source)}


def _segments(mask):
    start = None
    for i, value in enumerate(mask):
        if value is not False and start is None:
            start = i
        if value is False and start is not None:
            yield start, i - 1
            start = None
    if start is not None:
        yield start, len(mask) - 1


def _maxima(y, start, end):
    i = start
    while i <= end:
        j = i
        while j < end and y[j + 1] == y[i]:
            j += 1
        if (i > start or j < end) and (i == start or y[i] > y[i-1]) and (j == end or y[j] > y[j+1]):
            yield i, j
        i = j + 1


def _base(y, peak, boundary, direction):
    smallest = peak
    for i in range(peak + direction, boundary + direction, direction):
        if y[i] > y[peak]:
            break
        if y[i] < y[smallest]:
            smallest = i
    return smallest


def _cross(x, y, peak, base, level, direction):
    for outer in range(peak + direction, base + direction, direction):
        if y[outer] > level:
            continue
        if y[outer] == level:
            return {'indices': [outer, outer], 'wavelength_um': x[outer], 'bracket_um': [x[outer], x[outer]]}
        inner = outer - direction
        a, b = sorted((inner, outer))
        fraction = (level - y[a]) / (y[b] - y[a])
        return {'indices': [a, b], 'wavelength_um': x[a] + fraction * (x[b]-x[a]), 'bracket_um': [x[a], x[b]]}
    raise ValueError('Could not locate a bracket on a positive-prominence feature.')


def _feature(x, y, mask, seg, plateau, sign):
    start, end = seg
    left, right = plateau
    mid = (left + right) // 2  # a real sample, including on a plateau
    f = {'index': mid, 'wavelength_um': x[mid], 'frequency_thz': C_UM_THZ/x[mid],
         'power': sign*y[mid], 'plateau_um': [x[left], x[right]],
         'center_neighbors_um': [x[max(start, left-1)], x[min(end, right+1)]],
         'segment_indices': [start, end], 'prominence': None, 'width': None,
         'qualified_q': None, 'unbounded_valley_alert': False, 'flags': []}
    flags = f['flags']
    if left != right:
        flags.append('plateau')
    if left == start or right == end:
        flags.append('edge')
        if (left == start and start > 0) or (right == end and end < len(x)-1):
            flags.append('mask-boundary')
        return f
    lbase, rbase = _base(y, left, start, -1), _base(y, right, end, 1)
    prominence = y[mid] - max(y[lbase], y[rbase])
    f.update(prominence=prominence, base_indices=[lbase, rbase], base_power=[sign*y[lbase], sign*y[rbase]])
    if prominence < GATES['minimum_prominence']:
        flags.append('weak')
    if (lbase == start and start > 0) or (rbase == end and end < len(x)-1):
        flags.append('mask-boundary')
    if any(mask[i] is None for i in range(lbase, rbase+1)):
        flags.append('unverified-bins')
    if abs(y[lbase]-y[rbase]) > GATES['maximum_baseline_asymmetry'] * prominence:
        flags.append('asymmetric-baseline')
    level = y[mid] - .5 * prominence
    a = _cross(x, y, left, lbase, level, -1)
    b = _cross(x, y, right, rbase, level, 1)
    la, lb = a['wavelength_um'], b['wavelength_um']
    width = lb-la
    # Stable evaluation of |c/la - c/lb| for closely spaced optical wavelengths.
    if width <= 0:
        flags.append('numerical-resolution')
        return f
    df = C_UM_THZ * (width/la) / lb
    spacing = max(x[i+1]-x[i] for i in range(a['indices'][0], b['indices'][1]))
    sides = [(x[mid]-la)/spacing, (lb-x[mid])/spacing]
    if width/spacing < GATES['minimum_spacings'] or min(sides) < GATES['minimum_spacings_each_side']:
        flags.append('coarse')
    f['width'] = {'level': sign*level, 'left': a, 'right': b, 'wavelength_nm': width*1000,
                  'bracket_width_nm': [max(0, (b['bracket_um'][0]-a['bracket_um'][1])*1000),
                                       (b['bracket_um'][1]-a['bracket_um'][0])*1000],
                  'frequency_thz': df, 'q_estimate': f['frequency_thz']/df,
                  'max_spacing_nm': spacing*1000, 'spacings': width/spacing, 'side_spacings': sides}
    return f


def _shoulders(features, y):
    for a, b in zip(features, features[1:]):
        if a['segment_indices'] != b['segment_indices'] or not a['width'] or not b['width']:
            continue
        ai, bi = a['index'], b['index']
        valley = min(y[ai:bi+1])
        contrast = min(y[ai], y[bi]) - valley
        exterior = min(y[a['base_indices'][0]], y[b['base_indices'][1]])
        height = min(y[ai], y[bi])-exterior
        touching = a['width']['right']['wavelength_um'] >= b['width']['left']['wavelength_um']
        shallow = contrast < GATES['minimum_valley_fraction'] * height
        if shallow or touching:
            a['unbounded_valley_alert'] = b['unbounded_valley_alert'] = True
        distance_nm = 1000 * (b['wavelength_um'] - a['wavelength_um'])
        near = distance_nm <= GATES['maximum_shoulder_distance_widths'] * max(
            a['width']['wavelength_nm'], b['width']['wavelength_nm'])
        if touching or (near and shallow):
            for item in (a,b):
                if 'overlap' not in item['flags']:
                    item['flags'].append('overlap')


def inspect_spectrum(document, kind='peak'):
    """Find separated measured peaks or dips and report native brackets and eligibility."""
    if kind not in ('peak', 'dip'):
        raise ValueError('Choose peak or dip.')
    trace = normalize_spectrum(document)
    x, values, mask = trace['wavelength_um'], trace['power'], trace['valid_bin']
    sign = 1 if kind == 'peak' else -1
    y = [0.0 if p is None else sign*p for p in values]
    candidates = []
    for seg in _segments(mask):
        for plateau in _maxima(y, *seg):
            if len(candidates) >= MAX_FEATURES:
                raise ValueError(f'More than {MAX_FEATURES} candidate features. Select a narrower measured band.')
            candidates.append((seg,plateau))
    features = [_feature(x, y, mask, seg, plateau, sign) for seg, plateau in candidates]
    _shoulders(features, y)
    for item in features:
        if not item['flags'] and item['width'] is not None:
            item['qualified_q'] = item['width']['q_estimate']
        item['status'] = 'qualified' if item['qualified_q'] is not None else 'unresolved'
    steps = [1000*(b-a) for a,b in zip(x,x[1:])]
    return {'schema': 'isophotonix-resonance-inspection', 'schema_version': 1,
            'kind': kind, 'source': trace['source'], 'sample_count': len(x),
            'valid_samples': mask.count(True), 'rejected_samples': mask.count(False),
            'unverified_samples': mask.count(None), 'native_spacing_nm': [min(steps), median(steps), max(steps)],
            'gates': dict(GATES), 'features': features}
