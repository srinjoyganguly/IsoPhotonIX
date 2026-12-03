"""Freeze native short-r24 forecasts before scoring entirely disjoint measured Maxwell fields."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.joint_ring_poles import envelope, models
from scripts.loaded_ring_x_registration import ROOT, digest, key, read
from scripts.qualify_loaded_ring_poles import read_signals


WINDOWS=((3550.,4300.),(5000.,5750.))
PROTOCOL=ROOT/"docs/verification/ring-long-pole-forecast-protocol.json"


def freeze(parent,storage):
    m,raw=read(parent,key(24,"plus-half"))
    signal=read_signals(raw)
    t,z,support=envelope(signal["t"],signal["signals"])
    clock=t[0]+np.arange(1+int((5800-t[0])/(t[1]-t[0])))*(t[1]-t[0])
    ts=clock[np.logical_or.reduce([(clock>=lo)&(clock<=hi) for lo,hi in WINDOWS])]
    if ts[0]-signal["t"][-1]<=support:
        raise ValueError("The forecast would overlap the old measured window.")
    predictions=dict(times=ts)
    def projected(start,depth,rank,t0,period,roots,amps,scale):
        n=np.rint((ts-t0)/period).astype(int)
        if not np.allclose(t0+n*period,ts,rtol=0,atol=1e-7):
            raise ValueError("The prediction does not represent the physical detector lattice.")
        predictions[f"s{start}_d{depth}_r{rank}"]=(np.exp(n[:,None]*roots)@amps)*scale
    models(t,z,projected)
    if len(predictions)!=13 or not all(np.isfinite(x).all() for x in predictions.values()):
        raise ValueError("Incomplete short-run shared-pole fit.")
    if storage.exists():
        with np.load(storage,allow_pickle=False) as a:
            if set(a.files)!=set(predictions) or not all(np.array_equal(v,a[k]) for k,v in predictions.items()):
                raise ValueError("Frozen signed forecasts differ from the short-run fit.")
    else:
        np.savez_compressed(storage,**predictions)
    return dict(protocol_sha256=digest(PROTOCOL),prediction_file_sha256=digest(storage),
                training_code_sha256=digest(ROOT/"scripts/joint_ring_poles.py"),raw_short_field_sha256=digest(raw),
                training_acquisition_id=m["native"]["performance"]["acquisition_id"],
                first_and_last_forecast_times_um_over_c=[float(ts[0]),float(ts[-1])],number_of_points=len(ts),
                predictions={k:dict(rms_by_channel=np.sqrt(np.mean(abs(v)**2,axis=0)).tolist())
                             for k,v in predictions.items() if k!="times"})


def check(data,storage,frozen):
    snap=json.loads(frozen.read_bytes())
    if snap["prediction_file_sha256"]!=digest(storage) or snap["protocol_sha256"]!=digest(PROTOCOL):
        raise ValueError("Registered forecast changed after freezing.")
    m,file=read(data,key(24,"plus-half",2))
    _,straight=read(data,key(24,"bottom-reference"))
    physical=read_signals(file);noise=read_signals(straight)
    t,z,support=envelope(physical["t"],physical["signals"])
    noise_t=noise["t"];noise_select=noise_t>=noise_t[-1]-25.
    floor=np.sqrt(np.mean(noise["signals"][noise_select]**2,axis=0))
    windows=[]
    with np.load(storage,allow_pickle=False) as stored:
        times=stored["times"]
        for lo,hi in WINDOWS:
            select=(t>=lo)&(t<=hi);picks=(times>=lo)&(times<=hi)
            raw=(physical["t"]>=lo)&(physical["t"]<=hi)
            if not np.allclose(t[select],times[picks],atol=1e-7,rtol=0):
                raise ValueError("The new signed observations use a different clock.")
            observed=z[select];scale=np.sqrt(np.mean(physical["signals"][raw]**2,axis=0))
            ratio=scale/np.maximum(floor,np.finfo(float).tiny);noise_ok=bool(min(ratio)>=5.)
            rows={}
            for k in stored.files:
                if k=="times":continue
                err=stored[k][picks]-observed
                by_channel=np.linalg.norm(err,axis=0)/np.linalg.norm(observed,axis=0)
                joint=float(np.linalg.norm(err)/np.linalg.norm(observed))
                forecast_ok=bool(joint<=.15 and max(by_channel)<=.25)
                rows[k]=dict(joint_relative_l2=joint,channel_relative_l2=by_channel.tolist(),
                             forecast_error_pass=forecast_ok,qualified=forecast_ok and noise_ok)
            windows.append(dict(window_um_over_c=[lo,hi],samples=int(select.sum()),raw_to_straight_rms=ratio.tolist(),
                                above_noise_control=noise_ok,models=rows,models_qualified=sum(v["qualified"] for v in rows.values())))
    return dict(frozen_receipt_sha256=digest(frozen),new_native_acquisition_id=m["native"]["performance"]["acquisition_id"],
                new_field_sha256=digest(file),filter_full_support_um_over_c=support,windows=windows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("freeze","check"))
    for name in ("data","predictions","output"):p.add_argument(name,type=Path)
    p.add_argument("--frozen",type=Path)
    a=p.parse_args()
    row=freeze(a.data,a.predictions) if a.action=="freeze" else check(a.data,a.predictions,a.frozen)
    a.output.write_text(json.dumps(row,indent=2,allow_nan=False)+"\n")
