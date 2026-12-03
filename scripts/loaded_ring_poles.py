"""Passive cavity poles from authentic time-domain signals and independent half-power crossings."""

import ctypes as ct
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import sys
import numpy as np

BAND_UM = (1.535, 1.562)
BAND = (1/BAND_UM[1], 1/BAND_UM[0])
SPECTRAL_WAVES = np.arange(61400,62481,dtype=float)/40000.
WINDOWS = ((150.,.8),(150.,1.),(300.,1.))
METHODS = ('c-nf12','c-nf24','meep-cap12','meep-cap24')
CHANNELS = ('ring_east_Hz','ring_south_Hz','ring_north_Hz','drop_backward')
PROTOCOL = Path('docs/verification/loaded-ring-poles-protocol.json')


@lru_cache(maxsize=1)
def harminv_library():
    """Use only public libharminv functions from the registered Meep installation."""
    path=Path(sys.prefix)/'lib/libharminv.so'
    if not path.is_file():raise RuntimeError('Run the pole analysis in the registered Linux Meep environment.')
    lib=ct.CDLL(str(path))
    signatures={
        'harminv_data_create':([ct.c_int,ct.c_void_p,ct.c_double,ct.c_double,ct.c_int],ct.c_void_p),
        'harminv_data_destroy':([ct.c_void_p],None),'harminv_solve':([ct.c_void_p],None),
        'harminv_get_num_freqs':([ct.c_void_p],ct.c_int)}
    for name in ('freq','decay','freq_error'):
        signatures['harminv_get_'+name]=([ct.c_void_p,ct.c_int],ct.c_double)
    signatures['harminv_get_amplitude']=([ct.POINTER(ct.c_double),ct.c_void_p,ct.c_int],None)
    for name,(args,result) in signatures.items():
        func=getattr(lib,name);func.argtypes=args;func.restype=result
    return lib


def invert(signal,dt,method):
    rank=int(method[-2:]);values=np.ascontiguousarray(signal,dtype=np.complex128)
    if method.startswith('meep-cap'):
        import meep as mp
        bands=mp.py_do_harminv(values.tolist(),dt,*BAND,rank,1.1,0.,mp.inf,mp.inf,-1.,-1.)
        return [(complex(f),complex(a),float(abs(e))) for f,a,e in bands]
    lib=harminv_library()
    data=lib.harminv_data_create(len(values),values.ctypes.data,BAND[0]*dt,BAND[1]*dt,rank)
    if not data:raise RuntimeError('libharminv could not initialize the filter basis.')
    try:
        lib.harminv_solve(data)
        out=[]
        for k in range(lib.harminv_get_num_freqs(data)):
            freq=lib.harminv_get_freq(data,k)/dt
            fi=-lib.harminv_get_decay(data,k)/(2*np.pi*dt)
            amp=(ct.c_double*2)();lib.harminv_get_amplitude(amp,data,k)
            out.append((complex(freq,fi),complex(*amp),lib.harminv_get_freq_error(data,k)))
        return out
    finally:
        lib.harminv_data_destroy(data)


def row(freq,amp,error,span,level):
    quality=-freq.real/(2*freq.imag) if freq.imag!=0 else None
    tau=-1/(2*np.pi*freq.imag) if freq.imag<0 else None
    flags={'in_band':BAND[0]<=freq.real<=BAND[1], 'passive_finite_q':quality is not None and 50<=quality<=100000,
           'estimated_frequency_error':error<=1e-4,'normalized_amplitude':abs(amp)>=.01,
           'two_decay_intervals':tau is not None and span>=2*tau}
    return dict(f_r_cycles_per_um=freq.real,f_i_cycles_per_um=freq.imag,
                wavelength_nm=1000/freq.real if freq.real>0 else None,q=quality,amplitude_tau_um_c=tau,
                normalized_amplitude=[amp.real,amp.imag],trace_peak_for_normalization=level,
                estimated_relative_frequency_error=error,checks=flags,eligible=all(flags.values()))


def field_observations(times,signals):
    if len(times)<3 or signals.shape!=(len(times),4):raise ValueError('Four equally timed signals are required.')
    dt=float(np.median(np.diff(times)))
    if not np.allclose(np.diff(times),dt,rtol=0,atol=1e-10):raise ValueError('Harminv requires uniform physical sample times.')
    cases={}
    for channel,signal in zip(CHANNELS,signals.T):
        groups={}
        for start,scale in WINDOWS:
            sel=(times>=start)&(times<=scale*times[-1])
            segment=signal[sel];level=float(np.max(abs(segment)))
            if not np.isfinite(segment).all() or level<=0:raise ValueError('A probe has no finite signal.')
            for method in METHODS:
                win=f'{start:g}-{scale:g}-{method}';span=np.ptp(times[sel])
                roots=invert(segment/level,dt,method)
                groups[win]=[]
                for f,a,error in roots:
                    raw=[f.real,f.imag,a.real,a.imag,error]
                    if np.isfinite(raw).all():
                        groups[win].append(row(f,a,error,span,level))
                    else:
                        groups[win].append({'eligible':False,'nonfinite_native_result':
                            [float(v) if np.isfinite(v) else str(v) for v in raw],
                            'order':['frequency_real','frequency_imag','amplitude_real','amplitude_imag','error']})
        cases[channel]=groups
    return cases


def candidate_clusters(groups):
    """Need one unambiguous observation per window and method; avoid chain-linked poles."""
    eligible={k:[s for s in v if s['eligible']] for k,v in groups.items()}
    anchor=min(eligible,key=lambda k:len(eligible[k]))
    out=[]
    for s in eligible[anchor]:
        selected={}
        for key,items in eligible.items():
            nearby=[v for v in items if abs(v['wavelength_nm']-s['wavelength_nm'])<=.15]
            if len(nearby)!=1:break
            selected[key]=nearby[0]
        if len(selected)!=len(groups):continue
        w=np.array([v['wavelength_nm'] for v in selected.values()])
        q=np.array([v['q'] for v in selected.values()])
        if np.ptp(w)<=.15 and np.ptp(q)<=.15*np.median(q):
            out.append({'wavelength_nm':float(np.median(w)),'q':float(np.median(q)),
                        'wavelength_range_nm':[float(w.min()),float(w.max())],
                        'q_range':[float(q.min()),float(q.max())]})
    return out


def background_ratio(t,sig,reference_t,reference_sig,freq,tau):
    start=300+tau*np.log(2)
    def amplitude(times,values,lo,hi):
        dt=np.median(np.diff(times));select=(times>=lo)&(times<hi)
        if abs(select.sum()*dt-(hi-lo))>2*dt or select.sum()<4:return None
        return float(abs(np.mean(values[select]*np.exp(2j*np.pi*freq*times[select]))))
    background=amplitude(reference_t,reference_sig,120,150);device=amplitude(t,sig,start,start+30)
    return dict(straight=background,device=device,device_window_um_c=[start,start+30],
                ratio=None if background is None or device is None or background==0 else device/background,
                passed=background is not None and device is not None and device>0 and device>=3*background)


def common_poles(groups,t,signals,rt,rs,include_diagnostics=False):
    per={k:candidate_clusters(v) for k,v in groups.items()};out=[];attempts=[]
    for drop in per['drop_backward']:
        members={'drop_backward':drop}
        for key in CHANNELS[:3]:
            eligible=[v for v in per[key] if abs(v['wavelength_nm']-drop['wavelength_nm'])<=.15]
            if len(eligible)==1:members[key]=eligible[0]
        # Check full frequency/Q ranges across every member used in the claim.
        possible=[];rejected=[]
        for count in (3,2):
            for spatial in combinations([k for k in CHANNELS[:3] if k in members],count):
                keys=['drop_backward',*spatial]
                values=[members[k] for k in keys]
                wl=[q for a in values for q in a['wavelength_range_nm']]
                qq=[q for a in values for q in a['q_range']]
                pole_w=float(np.median([a['wavelength_nm'] for a in values]))
                q=float(np.median([a['q'] for a in values]))
                if np.ptp(wl)>.15 or np.ptp(qq)>.15*q:
                    rejected.append(dict(signals=keys,reason='Cluster uncertainty exceeds gate',wavelength_span_nm=np.ptp(wl),q_relative_span=np.ptp(qq)/q))
                    continue
                freq=1000/pole_w;tau=q/(np.pi*freq)
                bkg={k:background_ratio(t,signals[:,CHANNELS.index(k)],rt,rs[:,CHANNELS.index(k)],freq,tau) for k in keys}
                if all(v['passed'] for v in bkg.values()):
                    possible.append(dict(signals=keys,wavelength_nm=pole_w,q=q,wavelength_range_nm=[min(wl),max(wl)],
                                         q_range=[min(qq),max(qq)],amplitude_tau_um_c=tau,background=bkg))
                else:
                    rejected.append(dict(signals=keys,reason='Late signal to straight background fails',background=bkg))
            if possible:break
        attempts.append(dict(drop_cluster_nm=drop['wavelength_nm'],spatial_members=list(members),
                             accepted_subsets=[v['signals'] for v in possible],rejected_subsets=rejected))
        if possible:
            best=min(possible,key=lambda v:np.ptp(v['wavelength_range_nm']))
            best['other_matching_signal_subsets']=[v['signals'] for v in possible if v is not best];out.append(best)
    if include_diagnostics:return per,out,attempts
    return per,out


def linewidth(wave,power):
    w,p=np.asarray(wave),np.asarray(power)
    select=(w>=BAND_UM[0])&(w<=BAND_UM[1]);w=w[select];p=p[select]
    if len(w)<3 or not np.all(np.diff(w)>0) or not np.isfinite(p).all():raise ValueError('Invalid ordered power spectrum.')
    k=int(np.argmax(p));half=p[k]/2
    basic=dict(peak_um=float(w[k]),peak_power=float(p[k]),sample_count=int(len(w)),q=None,eligible=False)
    below=np.flatnonzero(p[:k]<half);above=np.flatnonzero(p[k+1:]<half)+k+1
    if not len(below) or not len(above):return basic
    l=int(below[-1]);r=int(above[0]);blue=float(np.interp(half,p[l:l+2],w[l:l+2]))
    red=float(np.interp(half,p[r-1:r+1][::-1],w[r-1:r+1][::-1]))
    interior=p[l+1:r]
    extrema=[j for j in range(l+1,r) if p[j]>=p[j-1] and p[j]>p[j+1] and p[j]>=.9*p[k]]
    lower_baseline=float(np.min(p[:k+1])/p[k]);upper_baseline=float(np.min(p[k:])/p[k])
    monotonic=bool(np.all(np.diff(p[l:k+1])>=0) and np.all(np.diff(p[k:r+1])<=0))
    samples=int(len(interior))
    basic.update(q=(1/w[k])/(1/blue-1/red),fwhm_nm=1000*(red-blue),crossing_um=[blue,red],
                 native_crossing_bracket_um=[[float(w[l]),float(w[l+1])],[float(w[r-1]),float(w[r])]],
                 halfwidth_ratio=(w[k]-blue)/(red-w[k]),near_peak_local_maxima=len(extrema),
                 blue_red_baseline_fraction=[lower_baseline,upper_baseline],sampling_within_line=samples,
                 monotonic_to_both_half_power_crossings=monotonic,
                 eligible=bool(samples>=5 and max(lower_baseline,upper_baseline)<=.1 and len(extrema)==1 and monotonic))
    return basic
