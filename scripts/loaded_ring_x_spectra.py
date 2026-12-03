"""Power and signed transport from the native fixed-port ring pulse time series."""
from pathlib import Path
import numpy as np

from scripts.loaded_ring_x_registration import key,read

EXACT_ANSYS=1.5500920771652973
MODE_WAVELENGTH=1.5483870967741937
WAVES=np.unique(np.r_[np.arange(15000,16001)/10000.,EXACT_ANSYS,MODE_WAVELENGTH])
CHANNELS=('reflection','through','drop','add_side')
OUTWARD=np.array([-1,1,-1,1])
FRACTIONS=(.8,.9,1.)
INTERVALS=((1.510,1.535),(1.535,1.562),(1.562,1.590))


def spectra(raw,waves=WAVES,with_fixed=False):
    t=raw['time_um_c'];trace=raw['projections']
    if len(t)<2 or trace.shape[0]!=len(t) or trace.shape[1]!=4 or trace.shape[-1]!=2:
        raise ValueError('Native four-port trace and times must align.')
    basis=raw.get('projection_wavelengths_um',np.array([1.49,1.52,1.55,1.58,1.61]))
    if trace.shape[2]!=len(basis):raise ValueError('Native modal basis size mismatch.')
    if min(waves)<min(basis) or max(waves)>max(basis):raise ValueError('Outside measured modal band.')
    indices=np.clip(np.searchsorted(basis,waves,side='right')-1,0,len(basis)-2)
    mixing=(waves-basis[indices])/(basis[indices+1]-basis[indices])
    out=np.empty((3,len(waves),4,2),complex)
    fixed=np.empty_like(out) if with_fixed else None
    j=int(np.clip(np.searchsorted(basis,MODE_WAVELENGTH)-1,0,len(basis)-2))
    fweight=(MODE_WAVELENGTH-basis[j])/(basis[j+1]-basis[j])
    cuts=[0,*[int(len(t)*p) for p in FRACTIONS]]
    dt=t[1]-t[0]
    for first in range(0,len(waves),48):
        sl=slice(first,min(first+48,len(waves)));w=waves[sl];rows=np.arange(len(w));i=indices[sl];a=mixing[sl]
        acc=np.zeros((len(w),*trace.shape[1:]),complex)
        for f,(lo,hi) in enumerate(zip(cuts,cuts[1:])):
            phase=np.exp(2j*np.pi*t[None,lo:hi]/w[:,None])
            dft=phase@trace[lo:hi].reshape(hi-lo,-1)
            acc+=dft.reshape(acc.shape)*dt
            out[f,sl]=(1-a[:,None,None])*acc[rows,:,i,:]+a[:,None,None]*acc[rows,:,i+1,:]
            if with_fixed:fixed[f,sl]=(1-fweight)*acc[:,:,j,:]+fweight*acc[:,:,j+1,:]
    return (out,fixed) if with_fixed else out


def native(data,mesh,role,scale=1):
    receipt,path=read(data,key(mesh,role,scale))
    with np.load(path,allow_pickle=False) as raw:
        signals,fixed=spectra(raw,with_fixed=True)
        raw_modes=raw['mode_neff']
        basis=raw.get('projection_wavelengths_um',np.array([1.49,1.52,1.55,1.58,1.61]))
        neff=np.interp(WAVES,basis,np.asarray(raw_modes[0],float))
        probe=raw['ring_Hz']
    return dict(receipt=receipt,signals=signals,fixed_signals=fixed,neff=neff,probe=probe)


def straight(data,waves=WAVES):
    a=data['signals'];inc=a[:,:,0,0];t=a[:,:,1,0]/inc
    x=data['receipt']['native_port_planes_x_um']
    length=x[1]-x[0];k=2*np.pi/waves
    prior=k*data['neff']*length;phase=np.angle(t)
    phase+=2*np.pi*np.rint((prior[None,:]-phase)/(2*np.pi))
    # The dense spectral grid resolves the sign of the group delay independently of winding.
    derivative=np.gradient(phase,k,axis=1)
    inc_ok=abs(inc[-1])>.03*max(abs(inc[-1]))
    valid=np.all((abs(phase-prior[None,:])<np.pi/2)&(derivative>0)&(abs(abs(t)**2-1)<.04),axis=0)&inc_ok
    nojump=np.max(abs(np.diff(phase,axis=1)),axis=1)<np.pi
    valid &= nojump.all() & (abs(t[:-1]-t[-1]).max(axis=0)<=.03)
    return dict(beta=phase/length,valid=valid,incident=inc,reflection=a[:,:,0,1]/inc,
                transfer=t,length_um=length,phase_prior_error=abs(phase-prior).max(axis=0))


def moved_planes(beta_in,beta_out,xin,xout,common):
    """Transform the incident and each outgoing mode between two known x coordinates."""
    return np.exp(1j*(OUTWARD[None,None,:]*beta_out*(common-xout)[None,None,:]
                     -beta_in[:,:,None]*(common[0]-xin)))


def extract(device,bottom,top):
    from scripts.calibrate_loaded_ring3d import field_stability
    m=device['receipt'];g=m['config']['geometry'];a=device['signals'];inc=bottom['incident']
    s=np.stack([a[:,:,0,1]-inc*bottom['reflection'],a[:,:,1,0],a[:,:,2,1],a[:,:,3,0]],axis=-1)/inc[:,:,None]
    p=abs(s)**2;loading=a[:,:,0,0]/inc
    beta=bottom['beta'];bout=np.stack((beta,beta,top['beta'],top['beta']),axis=-1)
    native_x=np.asarray(m['native_port_planes_x_um']);common=np.array([-3.85,3.85,-3.85,3.85])
    plane=moved_planes(beta,bout,native_x[0],native_x,common)
    delta=g['ring_x_shift_cells']/g['resolution']
    translated=np.exp(-1j*(beta[:,:,None]-OUTWARD[None,None,:]*bout)*delta)
    shared=s*plane*translated
    vendor=s*moved_planes(beta,bout,native_x[0],native_x,np.array([-4.2,4.2,-4.2,4.2]))*translated
    uncertainty=abs(shared[:-1]-shared[-1]).max(axis=0)
    p_unc=abs(p[:-1]-p[-1]).max(axis=0)
    phase_unc=abs(np.angle(shared[:-1]*shared[-1].conj())).max(axis=0)
    stability=field_stability(device['probe'],p[-1].sum(axis=-1),m['config']['duration_um_c'])
    common_valid=(bottom['valid']&top['valid']&(abs(abs(loading[-1])-1)<.05)&(abs(np.angle(loading[-1]))<.06)&
                  (p[-1].sum(axis=-1)<=1.05)&bool(stability['usable_spectrum']))
    power_valid=common_valid[:,None]&(p_unc<=.02)
    straight_floor=np.stack((abs(bottom['reflection'][-1]),abs(bottom['reflection'][-1]),
                             abs(top['reflection'][-1]),abs(top['reflection'][-1])),axis=1)
    floor=np.maximum(.02,3*np.maximum(straight_floor,uncertainty))
    phase_valid=power_valid&(abs(shared[-1])>floor)&(uncertainty<=.03)&(phase_unc<=.05)
    return {'s_native':s,'s_shared':shared,'s_vendor_planes':vendor,'power':p,'power_valid':power_valid,
            'phase_valid':phase_valid,'power_window_error':p_unc,'complex_window_error':uncertainty,
            'phase_window_error':phase_unc,'floor':floor,'loading':loading,'stability':stability}


def peaks(row):
    out=[]
    for lo,hi in INTERVALS:
        region=np.flatnonzero((WAVES>=lo)&(WAVES<hi))
        ids=np.asarray([region[np.argmax(p[region,2])] for p in row['power']])
        final=int(ids[-1]);l=WAVES[ids];v=row['power'][np.arange(3),ids,2]
        bound=(ids==region[0])|(ids==region[-1])
        qualified=bool(row['power_valid'][final,2] and not bound.any() and np.ptp(l)*1000<=.30+1e-10
                       and np.ptp(v)<=.02)
        out.append({'wavelength_um':float(l[-1]),'drop_power':float(v[-1]),
                    'window_peak_um':l.tolist(),'window_peak_power':v.tolist(),'qualified':qualified,
                    'window_position_span_nm':float(np.ptp(l)*1000),'window_power_span':float(np.ptp(v))})
    return out
