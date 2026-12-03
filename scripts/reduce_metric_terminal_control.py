"""Test a downstream termination with a fixed receiver, early signed fields, and blind echo lag."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.measure_finite_metric import sha
from scripts.measure_metric_delayed_return import complex_history, intervals
from scripts.metric_terminal_control import PROTOCOL


def lag_sweep(midpoints, original, extended):
    mids = np.asarray(midpoints, float)
    if not np.allclose(np.diff(mids), 60, atol=.12, rtol=0):
        raise ValueError("The echo comparison needs equally spaced physical 60 fs observations")
    quiet = (mids >= 1260) & (mids <= 1500)
    study = np.flatnonzero((mids >= 1560) & (mids <= 2460))
    if quiet.sum() < 3 or len(study) < 12:
        raise ValueError("Insufficient quiet or delayed-return temporal support")
    aq, bq = (np.median(v[quiet]) for v in (original, extended))
    if min(aq, bq) <= 0:
        raise ValueError("A positive measured quiet reference is required")
    a, b = original - aq, extended - bq
    lags = np.arange(-3, 6)
    # Fix the reference window once for every lag. Trim both ends so no candidate gains
    # a different physical support. Weight each interval by the baseline return strength.
    fixed = np.arange(study[0]-min(lags), study[-1]-max(lags)+1)
    if len(fixed)<5:
        raise ValueError("Insufficient common support for the signed delay comparison")
    weights = np.maximum(a[fixed], 0)
    def correlation(lag):
        other = b[fixed+lag]
        den = np.sqrt(np.sum(weights*a[fixed]**2) * np.sum(weights*other**2))
        return float(np.sum(weights*a[fixed]*other)/den) if den>0 else 0.
    scores = np.array([correlation(i) for i in lags])
    order = np.argsort(-scores)
    lag = int(lags[order[0]])
    populations = [int(np.count_nonzero(v[study] > 3*q)) for v,q in ((original,aq),(extended,bq))]
    resolved = min(populations)>=3 and scores[order[0]]>.5 and scores[order[0]]-scores[order[1]]>.05 and lag not in (min(lags),max(lags))
    return {"lags_fs": (60*lags).tolist(), "normalized_correlations": scores.tolist(),
            "fixed_reference_midpoints_fs": mids[fixed].tolist(),
            "quiet_RMS_per_120fs": [float(aq),float(bq)], "threefold_quiet_interval_counts": populations,
            "best_lag_fs": 60*lag, "best_minus_next_score": float(scores[order[0]]-scores[order[1]]),
            "resolves_an_interior_lag": bool(resolved), "predicted_positive_delay_qualified": bool(resolved and 80<=60*lag<=240)}


def read(path):
    return json.loads(path.read_bytes())


def early(original, perturbed):
    to, ref = original
    tn, cand = perturbed
    selected = np.flatnonzero((to>=359.9)&(to<=1440.1))
    matched = [int(np.argmin(abs(tn-to[i]))) for i in selected]
    if not len(matched) or np.max(abs(to[selected]-tn[matched]))>.12:
        raise ValueError("Early reference has different registered physical times")
    comparison = {}
    for key,label in (("return_history","S11"),("guide_history","S21")):
        a = complex_history(ref["spectrum"][key])[selected]
        b = complex_history(cand["spectrum"][key])[matched]
        comparison[label+"_complex_max_by_wavelength"] = np.max(abs(a-b),axis=0).tolist()
        comparison[label+"_power_pp_max_by_wavelength"] = (100*np.max(abs(abs(a)**2-abs(b)**2), axis=0)).tolist()
        above = (abs(a)>.01)&(abs(b)>.01)
        comparison[label+"_phase_max_where_both_amplitudes_above_0p01_rad"] = [
            float(np.max(abs(np.angle(b[above[:,i],i]*a[above[:,i],i].conj())))) if above[:,i].any() else None
            for i in range(a.shape[1])]
    comparison["common_windows_fs"] = to[selected].tolist()
    comparison["passes_early_guide_and_return"] = bool(max(comparison["S21_power_pp_max_by_wavelength"])<.1 and
                                                       max(comparison["S11_complex_max_by_wavelength"])<.0015)
    return comparison


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registered-receipt",required=True,type=Path)
    p.add_argument("--registered-spectrum",required=True,type=Path)
    p.add_argument("--data",type=Path,required=True,help="Parent of duration and lead-6um native study directories")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    nominal=(np.asarray(read(a.registered_receipt)["window_fs"]),read(a.registered_spectrum))
    sections, provenance, rows = {}, {}, {}
    stem="tidy3d-mirror-y-40nm-device-run-gpu.json"
    for study in ("duration","lead-6um"):
        folder=a.data/study; reg=folder/"native"/stem; spectral=folder/"spectrum.json"
        m=read(reg); r=read(spectral)
        if m["terminal_control"]!=study or m["protocol_sha256"]!=sha(PROTOCOL):
            raise ValueError("Native device was produced by another control")
        if m["performance"]["platform"]!="gpu" or min(m["window_fs"][-1],3600)<2999.9:
            raise ValueError("Control lacks the registered minimum native GPU duration")
        sections[study]=(np.asarray(m["window_fs"]),r)
        rows[study]=m
        provenance[study]={"device_receipt_sha256":sha(reg),"spectrum_sha256":sha(spectral),"device_raw_sha256":m["raw_sha256"],
                         "CUDA_seconds":m["performance"]["cuda_event_elapsed_seconds"],"executed_steps":m["executed_steps"],
                         "native_duration_qualified":m["duration"]["qualified"],"final_duration_fs":m["window_fs"][-1]}
    for k in ("source_eh_sha256","source_delay_sha256","upper_z_colocated_um","output_x_lower_edge_um","dt_seconds"):
        if rows["duration"][k]!=rows["lead-6um"][k]:
            raise ValueError("Native control changes a registered physical input: "+k)
    t0,r0=sections["duration"];t1,r1=sections["lead-6um"]
    count=min(len(t0),len(t1)); t0,t1=t0[:count],t1[:count]
    np.testing.assert_allclose(t0,t1,atol=.12,rtol=0)
    def rates(v):
        hs=complex_history(v["spectrum"]["return_history"])[:count]
        return intervals({"real":hs.real,"imag":hs.imag},t0)
    curves=[rates(r0),rates(r1)]; mid=(t0[1:]+t0[:-1])/2
    lag=lag_sweep(mid,*curves)
    controls={key:early(nominal,sections[key]) for key in sections}
    controls["between_new_domains"]=early(sections["duration"],sections["lead-6um"])
    out={"scope":"Physical continuation of the same straight output strip, with its receiver and source held fixed.",
         "protocol_sha256":sha(PROTOCOL),"stages":provenance,"registered_original_raw_sha256":read(a.registered_receipt)["raw_sha256"],
         "early_controls":controls,"late_lag":lag,"midpoints_fs":mid.tolist(),"S11_RMS_per_120fs":{k:v.tolist() for k,v in zip(sections,curves,strict=True)},
         "termination_side_response_qualified":all(v["passes_early_guide_and_return"] for v in controls.values()) and lag["predicted_positive_delay_qualified"]}
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
