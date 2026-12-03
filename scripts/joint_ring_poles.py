"""Shared temporal poles of measured Hz and drop-port traces with disjoint prediction windows."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve, firwin

from scripts.loaded_ring_x_registration import ROOT,digest,key,read
from scripts.qualify_loaded_ring_poles import read_signals

PROTOCOL=ROOT/"docs/verification/ring-joint-poles-protocol.json"
FC=1/1.55


def envelope(times,signals):
    dt=np.median(np.diff(times))
    if not np.allclose(np.diff(times),dt,rtol=1e-10,atol=1e-10):raise ValueError("Nonuniform raw time sample.")
    half=round(120.5/dt)
    kernel=firwin(2*half+1,.022,window=("kaiser",8),fs=1/dt)
    z=signals*np.exp(2j*np.pi*FC*times[:,None])
    filtered=fftconvolve(z,kernel[:,None],axes=0,mode="valid")
    thin=max(1,round(5/dt))
    return times[half:len(times)-half:thin],filtered[::thin],2*half*dt


def models(t,z,future=None):
    results=[]
    for start in (350,500):
        train=(t>=start)&(t<=1800)
        late=(t>=2150)&(t<=2800)
        y=z[train]
        scale=np.sqrt(np.mean(abs(y)**2,axis=0))
        if (scale==0).any():raise ValueError("An observed shared-pole channel has zero training signal.")
        y=y/scale
        step=float(t[1]-t[0]);idx=np.rint((t[late]-t[train][0])/step).astype(int)
        truth=z[late]/scale
        for depth in (48,72):
            c,n=len(scale),len(y)-depth
            hankel=np.stack([y[i:i+n].T for i in range(depth+1)]).reshape((depth+1)*c,n)
            h0,h1=hankel[:-c],hankel[c:]
            u,s,vh=np.linalg.svd(h0,full_matrices=False)
            for rank in (4,6,8):
                a=(u[:,:rank].conj().T @ h1 @ vh[:rank].conj().T)/s[None,:rank]
                poles=np.linalg.eigvals(a).astype(complex)
                log=np.log(poles)
                train_basis=np.exp(np.arange(len(y))[:,None]*log)
                amplitudes=np.linalg.lstsq(train_basis,y,rcond=1e-12)[0]
                if future is not None:
                    future(start,depth,rank,t[train][0],step,log,amplitudes,scale)
                pred=np.exp(idx[:,None]*log)@amplitudes
                residual=pred-truth
                channel=np.linalg.norm(residual,axis=0)/np.linalg.norm(truth,axis=0)
                aggregate=np.linalg.norm(residual)/np.linalg.norm(truth)
                eligible=[]
                for root,amp in zip(log,amplitudes):
                    f=FC-root.imag/(2*np.pi*step)
                    damping=-root.real/step
                    if f<=0:continue
                    wavelength=1000/f
                    q=np.pi*f/damping if damping>0 else None
                    if 1535<=wavelength<=1562 and q is not None and 50<=q<=20000 and (abs(amp)>=.02).sum()>=2:
                        eligible.append(dict(wavelength_nm=float(wavelength),q=float(q),frequency_per_um=float(f),
                                             amplitude_decay_per_um=float(damping),normalized_amplitudes=abs(amp).tolist()))
                results.append(dict(start_um_over_c=start,depth=depth,rank=rank,
                                    retained_to_first_singular_value=float(s[rank-1]/s[0]),
                                    eligible_poles=sorted(eligible,key=lambda b:b["wavelength_nm"]),
                                    late_relative_norm=float(aggregate),late_channel_relative_norm=channel.tolist(),
                                    forecast_pass=bool(aggregate<=.2 and (channel<=.25).sum()>=3)))
    return results


def matched(models,target,half_width):
    candidates=[[r for r in m["eligible_poles"] if abs(r["wavelength_nm"]-target)<=half_width] for m in models]
    counts=[len(v) for v in candidates]
    if not all(v==1 for v in counts):
        return dict(counts=counts,stable_single=False)
    freq=[v[0]["wavelength_nm"] for v in candidates]
    q=np.array([v[0]["q"] for v in candidates])
    drift=float(np.ptp(q)/np.median(q))
    return dict(counts=counts,median_nm=float(np.median(freq)),wavelength_span_nm=float(np.ptp(freq)),
                median_q=float(np.median(q)),relative_q_span=drift,stable_single=bool(np.ptp(freq)<=.15 and drift<=.15))


def manufactured():
    t=np.arange(0.,3200.,.18)
    final=[]
    rng=np.random.default_rng(240624)
    for num in (1,2):
        lams=(1548.5,1553.1)[:num];qs=(850,1200)[:num]
        modes=np.array([[1.,.6j,-.5+.2j,.8-.3j],[.3+.8j,-.4j,1.,-.6+.3j]])
        sig=np.zeros((len(t),4))
        for lam,q,amp in zip(lams,qs,modes):
            f=1000/lam
            sig+=np.real(np.exp((-np.pi*f/q-2j*np.pi*f)*t[:,None])*amp)
        sig+=1e-5*rng.normal(size=sig.shape)
        tt,zz,_=envelope(t,sig)
        views=models(tt,zz)
        checks=[matched(views,w,.25) for w in lams]
        physical=[]
        for root,w,q in zip(checks,lams,qs):
            physical.append(bool(root["stable_single"] and abs(root["median_nm"]-w)<=.08 and abs(root["median_q"]/q-1)<=.1))
        unique=all(len(m["eligible_poles"])==num for m in views)
        final.append(dict(mode_count=num,expected_wavelength_nm=lams,expected_q=qs,matches=checks,
                          exact_count_in_all_models=unique,forecast_pass=all(m["forecast_pass"] for m in views),
                          passed=bool(all(physical) and unique and all(m["forecast_pass"] for m in views))))
    return final


def run(data,receipt):
    phys=json.loads(receipt.read_bytes())
    mesh=json.loads((data/"certificate.json").read_bytes()).get("mesh",24)
    m,raw=read(data,key(mesh,"plus-half"))
    lo,base=read(data,key(mesh,"bottom-reference"))
    signals=read_signals(raw);noise=read_signals(base)
    if digest(raw)!=phys["native_timings"]["plus-half"]["field_sha256"]:raise ValueError("Unexpected preserved native ring fields.")
    t=signals["t"]
    if t[-1]<2850 or m["config"]["geometry"]["pulse_end_um_c"]>=100:raise ValueError("No independent late prediction interval is available.")
    tt,zz,support=envelope(t,signals["signals"])
    if 2150-1800<=support:raise ValueError("Held-out physical input would leak into the training filter.")
    fit=models(tt,zz)
    line=phys["temporal_pole_check"]
    if "current" in line:line=line["current"]
    spectral=line["window_DFT_half_max"][-1]
    target=1000*spectral["peak_um"];width=spectral["fwhm_nm"]
    accepted=matched(fit,target,width/2)
    selected=noise["t"]>=noise["t"][-1]-25
    floor=np.sqrt(np.mean(noise["signals"][selected]**2,axis=0))
    amp=np.sqrt(np.mean(signals["signals"][(t>=2150)&(t<=2800)]**2,axis=0))
    ratio=amp/np.maximum(floor,np.finfo(float).tiny)
    agreement=abs(accepted["median_q"]/spectral["q"]-1) if accepted["stable_single"] else None
    controls=manufactured()
    physical=bool(accepted["stable_single"] and all(m["forecast_pass"] for m in fit) and min(ratio)>=5 and all(c["passed"] for c in controls))
    return dict(protocol_sha256=digest(PROTOCOL),analysis_sha256=digest(Path(__file__)),native_acquisition_id=m["native"]["performance"]["acquisition_id"],
                field_sha256=digest(raw),straight_control_sha256=digest(base),registered_optical_receipt_sha256=digest(receipt),
                mesh_cells_per_um=mesh,time_unit="um/c",carrier_cycles_per_um=FC,filter_full_support_um_over_c=support,
                training_end=1800,holdout_interval=[2150,2800],straight_noise_time=[float(noise["t"][selected][0]),float(noise["t"][-1])],
                late_to_straight_raw_field_rms=ratio.tolist(),spectral_peak_nm=target,spectral_fwhm_nm=width,spectral_q=spectral["q"],
                models=fit,shared_central=accepted,all_forecasts_pass=all(m["forecast_pass"] for m in fit),
                synthetic_controls=controls,pole_qualified=physical,relative_q_to_spectral=agreement,
                loaded_q_time_and_frequency_qualified=bool(physical and agreement is not None and agreement<=.20 and spectral["eligible"]),
                interpretation="Shared decaying response is separately tested against unseen late fields in all four channels. Ambiguous model counts, signal below the straight control, unstable fits or unresolved temporal modes remain recorded.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    p.add_argument("physical_receipt",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(run(a.data,a.physical_receipt),indent=2,allow_nan=False)+"\n")
