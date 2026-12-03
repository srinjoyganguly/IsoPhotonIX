"""Forecast the blue-port time tail from measured complex increments, and test it on true later fields."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.loaded_ring_x_registration import ROOT,digest,key,read
from scripts.loaded_ring_x_spectra import EXACT_ANSYS

PROTOCOL=ROOT/"docs/verification/ring-blue-tail-protocol.json"
FUTURE=(1.6,1.8,2.)


def waveform(raw,wl,port,direction):
    p=raw["projections"][:,port,:,direction]
    bases=raw.get("projection_wavelengths_um",np.array([1.49,1.52,1.55,1.58,1.61]))
    ii=np.clip(np.searchsorted(bases,wl,side="right")-1,0,len(bases)-2)
    alpha=(wl-bases[ii])/(bases[ii+1]-bases[ii])
    return (1-alpha)*p[:,ii]+alpha*p[:,ii+1]


def values(data,wl,nbase,fractions,scale):
    d,dev=read(data,key(24,"plus-half",scale))
    ref,rp=read(data,key(24,"bottom-reference"))
    with np.load(rp,allow_pickle=False) as r,np.load(dev,allow_pickle=False) as a:
        t=a["time_um_c"];tr=r["time_um_c"]
        drive=np.sum(np.exp(2j*np.pi*tr/wl)*waveform(r,wl,0,0))*(tr[1]-tr[0])
        if abs(drive)<=1e-12:raise ValueError("Missing incident signed-reference field.")
        v=np.cumsum(np.exp(2j*np.pi*t/wl)*waveform(a,wl,2,1))*(t[1]-t[0])/drive
        if nbase is None:nbase=len(t)
        rows=[]
        for f in fractions:
            n=int(nbase*f)
            if not 1<=n<=len(t):raise ValueError("Requested field acquisition has insufficient duration.")
            rows.append(dict(fraction_of_short_run=f,native_time_um_over_c=float(t[n-1]),
                             transfer=[float(v[n-1].real),float(v[n-1].imag)],power=float(abs(v[n-1])**2)))
    return rows,nbase,d["native"]["performance"]["acquisition_id"]


def estimate(values):
    a,b,c=(complex(*r["transfer"]) for r in values)
    d0,d1=b-a,c-b
    if min(abs(d0),abs(d1))<=1e-7:return None
    r=d1/d0
    return r,d1,c


def predict(model,n):
    r,d1,last=model
    return last+d1*sum(r**i for i in range(1,n+1))


def score(predicted,observed):
    x=complex(*observed["transfer"])
    return dict(predicted_S=[predicted.real,predicted.imag],predicted_power=abs(predicted)**2,
                actual_S=observed["transfer"],actual_power=observed["power"],
                complex_error=float(abs(predicted-x)),power_error=float(abs(abs(predicted)**2-abs(x)**2)),
                passed=bool(abs(predicted-x)<=.02 and abs(abs(predicted)**2-abs(x)**2)<=.02))


def build(data,physical):
    native=json.loads(physical.read_bytes());peaks=native["all_three_peaks"]
    blue=peaks[0]["wavelength_um"]
    wavelengths={"blue_minus_0p1nm":blue-.0001,"blue":blue,"blue_plus_0p1nm":blue+.0001,
                 "central":peaks[1]["wavelength_um"],"red":peaks[2]["wavelength_um"],"filed":EXACT_ANSYS}
    result={}
    for name,lam in wavelengths.items():
        raw,n,identity=values(data,lam,None,(.5,.6,.7,.8,.9,1.),1)
        cross=estimate(raw[1:4])
        holdout=None;last=None;future=None
        if cross is not None:
            holdout=[score(predict(cross,k),raw[3+k]) for k in (1,2)]
        passed=cross is not None and abs(cross[0])<1 and all(z["passed"] for z in holdout)
        if passed:
            last=estimate(raw[3:6])
            if last is not None and abs(last[0])<1:
                series=[predict(last,nsteps) for nsteps in (6,8,10)]
                future=[dict(fraction_of_short_run=f,transfer=[a.real,a.imag],power=abs(a)**2) for f,a in zip(FUTURE,series)]
        pair=lambda v:[float(v.real),float(v.imag)] if v is not None else None
        result[name]=dict(wavelength_um=lam,raw_short_observations=raw,
                          crossvalidation_multiplier=pair(cross[0] if cross is not None else None),
                          crossvalidation=holdout,training_prediction_pass=bool(passed),
                          later_multiplier=pair(last[0] if last is not None else None),forecast=future)
    return dict(protocol_sha256=digest(PROTOCOL),analysis_sha256=digest(Path(__file__)),native_receipt_sha256=digest(physical),
                acquisition_id=identity,number_of_short_native_samples=n,cases=result,
                interpretation="This time-tail extrapolation compares one measured finite-time complex transfer to independent future measurements. It does not establish a physical loaded Q or authorize a finer run.")


def validate(data,forecast):
    original=json.loads(forecast.read_bytes())
    if original["protocol_sha256"]!=digest(PROTOCOL):raise ValueError("Unregistered transient forecast.")
    cases={}
    for name,obs in original["cases"].items():
        rows,_,identity=values(data,obs["wavelength_um"],original["number_of_short_native_samples"],FUTURE,2)
        forecasts=obs["forecast"]
        scored=[score(complex(*z["transfer"]),a) for z,a in zip(forecasts,rows)] if forecasts is not None else None
        cases[name]=dict(measured=rows,scored=scored,passed=bool(scored and all(x["passed"] for x in scored)))
    return dict(frozen_prediction_sha256=digest(forecast),new_native_acquisition_id=identity,cases=cases)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("predict","verify"));parser.add_argument("data",type=Path)
    parser.add_argument("evidence",type=Path);parser.add_argument("output",type=Path)
    a=parser.parse_args()
    obj=build(a.data,a.evidence) if a.action=="predict" else validate(a.data,a.evidence)
    a.output.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
