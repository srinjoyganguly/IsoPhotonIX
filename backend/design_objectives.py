"""Compare only measured, qualified powers on a shared native wavelength grid."""
import math


def _binomial_tail(n, k, probability):
    return sum(math.comb(n, j)*probability**j*(1.-probability)**(n-j) for j in range(k,n+1))


def _inverse_tail(n, k, value):
    low, high = 0., 1.
    for _ in range(64):
        middle = (low+high)/2
        if _binomial_tail(n,k,middle) < value:
            low = middle
        else:
            high = middle
    return (low+high)/2


def exact_interval(successes, n, confidence=.95):
    """Equal-tailed two-sided Clopper–Pearson interval for independent Bernoulli trials."""
    if type(n) is not int or type(successes) is not int or not 0 <= successes <= n <= 32 or n == 0:
        raise ValueError('Choose a valid count from one to 32 independent trials.')
    if not math.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError('Confidence must lie strictly between zero and one.')
    alpha=(1-confidence)/2
    return (0. if successes==0 else _inverse_tail(n,successes,alpha),
            1. if successes==n else _inverse_tail(n,successes+1,1-alpha))


def _refine(axis, best):
    values=sorted(axis['values'])
    i=values.index(best)
    if i==0:
        proposed=[best,(best+values[1])/2,values[1]]
    elif i==len(values)-1:
        proposed=[values[-2],(best+values[-2])/2,best]
    else:
        proposed=[(best+values[i-1])/2,best,(best+values[i+1])/2]
    return {'parameter':axis['parameter'],'objects':axis['objects'],'values':proposed}


def analyze(report, objective='maximize-minimum', threshold=.25):
    if objective not in ('maximize-minimum','minimize-maximum') or type(threshold) not in (float,int) or not math.isfinite(threshold) or threshold < 0:
        raise ValueError('Choose a band-power objective and a finite nonnegative threshold.')
    maximize=objective=='maximize-minimum'
    rows=[]
    wavelength=None
    channels=set()
    for case in report['cases']:
        series=case['samples']
        row={'index':case['index'],'job_id':case['job_id'],'coordinates':case['coordinates'],
             'config_sha256':case['config_sha256'],'status':case['status'],'score':None,'met_threshold':None}
        if not series or case['status']!='completed':
            row['reason']=case.get('error') or 'A complete measured spectral channel is required.'
        else:
            grid=[s['wavelength_um'] for s in series]
            if wavelength is None: wavelength=grid
            if grid != wavelength:
                raise ValueError('Ranking requires identical native wavelength samples for every design.')
            channels.add(case['channel'])
            if len(channels)>1:
                raise ValueError('Ranking requires the same physical observable for every design.')
            if any(not s['valid'] or s['power'] is None or not math.isfinite(s['power']) or s['power']<0 for s in series):
                row['reason']='The objective band contains an unresolved native power.'
            else:
                limiting=(min if maximize else max)(series,key=lambda s:s['power'])
                row.update(score=limiting['power'],limiting_wavelength_um=limiting['wavelength_um'],
                           met_threshold=limiting['power']>=threshold if maximize else limiting['power']<=threshold)
        rows.append(row)
    eligible=[r for r in rows if r['score'] is not None]
    ranked=sorted(eligible,key=lambda r:((-1 if maximize else 1)*r['score'],r['index']))
    best=ranked[0] if ranked else None
    n=report['count'];passed=sum(r['met_threshold'] is True for r in rows)
    unresolved=n-len(eligible)
    terminal=report['fully_submitted'] and all(r['status'] in ('completed','failed','cancelled') for r in rows)
    sampling=report.get('sampling',{'kind':'cartesian'})
    uncertainty=None;refinement=None
    if terminal and sampling['kind']=='independent-uniform':
        uncertainty={'assumption':'Independent uniform dimensions over the supplied axis bounds and a deterministic acceptance rule.',
                     'confidence':.95,'method':'two-sided equal-tailed Clopper-Pearson',
                     'point_estimate':passed/n if unresolved==0 else None,
                     'realized_fraction_bounds':[passed/n,(passed+unresolved)/n],
                     'confidence_interval':[exact_interval(passed,n)[0],exact_interval(passed+unresolved,n)[1]]}
    elif best and terminal and unresolved==0:
        refinement=[_refine(a,v) for a,v in zip(report['axes'],best['coordinates'])]
    return {'schema':'isophotonix-measured-design-objective-v1','request_id':report['request_id'],
            'plan_sha256':report['plan_sha256'],'sampling':sampling,'axes':report['axes'],
            'solver':report['solver'],'device':report['device'],'channel':next(iter(channels),None),
            'wavelength_um':wavelength,'objective':objective,'threshold':threshold,'terminal':terminal,
            'count':n,'passed':passed,'failed':len(eligible)-passed,'unresolved':unresolved,
            'ranked_case_indices':[r['index'] for r in ranked],'best_measured':best,
            'rows':rows,'refined_axes':refinement,'process_uncertainty':uncertainty}
