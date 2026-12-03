"""Physical order and circular-phase comparisons shared by Studio and portable studies."""
import math

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class Criteria(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', allow_inf_nan=False)
    absolute_power: float = Field(default=.005, gt=0., le=.2)
    phase_rad: float = Field(default=.08, gt=0., le=math.pi)
    phase_power_floor: float = Field(default=.01, gt=0., le=.25)
    flux_closure: float = Field(default=1e-8, gt=0., le=.01)


def _sample(wavelength, order, direction, value):
    return {'wavelength_um':float(wavelength), 'order':int(order), 'direction':direction, 'value':float(value)}


def _extreme(current, delta, mask, wl, orders, direction):
    if not mask.any():
        return current
    idx = np.unravel_index(np.argmax(np.where(mask, delta, -np.inf)), delta.shape)
    candidate = _sample(wl[idx[0]], orders[idx[1]], direction, delta[idx])
    return candidate if current is None or candidate['value'] > current['value'] else current


def compare_pair(config, first, second, criteria):
    """Keep native wavelength and signed order identities. Never align or fit a phase."""
    wl, orders = first['wavelength_um'], first['orders']
    index = np.searchsorted(second['orders'], orders)
    if (not np.array_equal(wl, second['wavelength_um']) or np.any(index >= len(second['orders']))
            or not np.array_equal(second['orders'][index], orders)):
        raise ValueError('A refinement changes the native wavelengths or drops signed diffraction orders.')
    valid = first['valid_bin'] & second['valid_bin']
    x = config['top_index']*np.sin(np.deg2rad(config['incidence_deg'])) + wl[:,None]*orders[None,:]/config['period_um']
    worst_power = worst_phase = None
    counts = dict(propagating=0, qualified_phase=0, weak_both=0, crossed_phase_floor=0, grazing=0)
    for direction, medium in [('r','top_index'), ('t','bottom_index')]:
        q2 = config[medium]**2-x**2
        cutoff = abs(q2) <= 1e-12*max(1.,config[medium]**2)
        counts['grazing'] += int(cutoff.sum())
        propagating = valid[:,None] & (q2 > 0) & ~cutoff
        power1, power2 = first['power_'+direction], second['power_'+direction][:,index]
        strong1 = power1 > criteria.phase_power_floor
        strong2 = power2 > criteria.phase_power_floor
        phase = propagating & strong1 & strong2
        counts['propagating'] += int(propagating.sum())
        counts['qualified_phase'] += int(phase.sum())
        counts['weak_both'] += int((propagating & ~strong1 & ~strong2).sum())
        counts['crossed_phase_floor'] += int((propagating & (strong1 ^ strong2)).sum())
        worst_power = _extreme(worst_power, abs(power2-power1), propagating, wl, orders, direction)
        turn = np.abs(np.angle(second[direction][:,index]*np.conj(first[direction])))
        worst_phase = _extreme(worst_phase, turn, phase, wl, orders, direction)
    flux = [np.abs(np.sum(a['power_r'][valid]+a['power_t'][valid],axis=1)-1.) for a in (first,second)]
    closure = max(float(np.max(v)) for v in flux) if valid.any() else None
    fail = ((worst_power is not None and worst_power['value'] > criteria.absolute_power)
            or (worst_phase is not None and worst_phase['value'] > criteria.phase_rad)
            or (closure is not None and closure > criteria.flux_closure))
    unresolved = not valid.all() or counts['crossed_phase_floor'] or counts['grazing'] or worst_phase is None
    return {'half_orders':[int(orders[-1]), int(second['orders'][-1])],
            'status':'failed' if fail else 'inconclusive' if unresolved else 'passed',
            'wavelengths':len(wl), 'invalid_wavelengths_um':wl[~valid].tolist(), 'channel_counts':counts,
            'maximum_power_change':worst_power, 'maximum_eligible_phase_change_rad':worst_phase,
            'maximum_flux_closure_error':closure}


def decision(pairs, complete):
    outcomes = [pair['status'] for pair in pairs]
    first_two = None
    # Require two consecutive qualifying refinements at the end of the measured sequence.
    for i in range(len(outcomes)-1, 0, -1):
        if outcomes[i] != 'passed' or outcomes[i-1] != 'passed':
            break
        first_two = pairs[i]['half_orders'][1]
    recommended = first_two if complete else None
    status = ('incomplete' if not complete else 'passed' if recommended is not None else
              'failed' if 'failed' in outcomes[-2:] else 'inconclusive')
    return status, recommended
