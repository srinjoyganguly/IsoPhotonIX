"""Put the native Ez colocation point exactly on the physical measurement plane."""
import numpy as np


def fitted_widths(nominal, total, before, after, ratio=1.36):
    """Keep the number of cells and the planned grading, constrained by fixed neighbouring widths."""
    idx=np.arange(1,len(nominal)+1)
    lower=np.maximum(before/ratio**idx,after/ratio**idx[::-1])
    upper=np.minimum(before*ratio**idx,after*ratio**idx[::-1])
    if not (np.sum(lower)<=total<=np.sum(upper)):
        raise ValueError('The requested physical plane cannot fit within this graded mesh.')
    low,high=0.,10.
    for _ in range(58):
        scale=(low+high)/2
        if np.clip(scale*nominal,lower,upper).sum()<total:
            low=scale
        else:
            high=scale
    return np.clip(.5*(low+high)*nominal,lower,upper)


def center_observation(z, at=.93, receiver_top=.91, source=1.18, oxide_top=.68):
    """Redistribute only clear-air cells, with the original count and fixed material and source edges."""
    arr=np.asarray(z,dtype=float).copy()
    a,b,c=[int(np.argmin(abs(arr-p))) for p in (oxide_top,receiver_top,source)]
    if not np.allclose(arr[[a,b,c]],[oxide_top,receiver_top,source],atol=1e-12,rtol=0) or min(b-a,c-b)<4:
        raise ValueError('Missing physical oxide, receiver or source registration.')
    width=2*(at-receiver_top)
    under=fitted_widths(np.diff(arr[a:b+1]),receiver_top-oxide_top,arr[a]-arr[a-1],width)
    above=fitted_widths(np.diff(arr[b:c+1])[1:],source-(receiver_top+width),width,arr[c+1]-arr[c])
    arr[a+1:b]=oxide_top+np.cumsum(under)[:-1]
    arr[b+1:c]=receiver_top+np.cumsum(np.r_[width,above])[:-1]
    if abs((arr[b]+arr[b+1])/2-at)>1e-12 or not np.all(np.diff(arr)>0):
        raise ValueError('Field co-location missed its physical plane.')
    ratios=np.diff(arr)[1:]/np.diff(arr)[:-1]
    if max(ratios.max(),(1/ratios).max())>=1.4:
        raise ValueError('Metric gradation exceeded the registered neighbour bound.')
    return arr,b
