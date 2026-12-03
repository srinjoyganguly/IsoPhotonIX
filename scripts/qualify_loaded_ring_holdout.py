"""Test the single-pole interpretation of four native ring signals on disjoint late samples."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scripts.loaded_ring_poles import CHANNELS
from scripts.loaded_ring_x_registration import digest, key, read
from scripts.qualify_loaded_ring_poles import finite_json, read_signals

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/"docs/verification/loaded-ring-holdout-protocol.json"
RULES=json.loads(PROTOCOL.read_bytes())
CENTERS=RULES["intervals"]
LIMIT=RULES["gates"]
F0=1/1.55
STEP=50.


def envelope(t,field,centers,sigma):
    y=[]
    for center in centers:
        offset=t-center
        inside=abs(offset)<=4*sigma
        if t[0]>center-4*sigma or t[-1]<center+4*sigma or not inside.any():
            raise ValueError("The raw sample record does not cover the full registered kernel.")
        weights=np.exp(-.5*(offset[inside]/sigma)**2)
        y.append(np.sum(field[inside]*weights*np.exp(2j*np.pi*F0*t[inside]))/np.sum(weights))
    return np.asarray(y)


def estimate(a):
    scale=np.max(abs(a))
    if scale<=0:return None
    x=a/scale
    denominator=np.vdot(x[:-1],x[:-1]).real
    if denominator==0:return None
    multiplier=np.vdot(x[:-1],x[1:])/denominator
    magnitude=abs(multiplier)
    if magnitude==0 or not np.isfinite(magnitude):return None
    gamma=-np.log(magnitude)/STEP
    freq=F0-np.angle(multiplier)/(2*np.pi*STEP)
    if not np.isfinite(gamma) or not np.isfinite(freq) or freq<=0:return None
    return dict(multiplier=[multiplier.real,multiplier.imag],frequency_per_um=freq,wavelength_nm=1000/freq,
                gamma_c_per_um=gamma,q=np.pi*freq/gamma if gamma>0 else None)


def one_width(t,field,sigma):
    early=np.array(CENTERS["training_centers_um_c"]);late=np.array(CENTERS["holdout_centers_um_c"])
    if early[0]-4*sigma<=CENTERS["source_off_um_c"] or early[-1]+4*sigma>=late[0]-4*sigma:
        raise ValueError("Registered source-off or holdout separation is invalid.")
    a=envelope(t,field,early,sigma);b=envelope(t,field,late,sigma)
    first,last=estimate(a),estimate(b)
    complex_pairs=lambda values:[[float(z.real),float(z.imag)] for z in values]
    out={"early_envelope":complex_pairs(a),"heldout_envelope":complex_pairs(b),"early_estimate":first,
         "heldout_estimate":last,"qualified":False}
    if first is None or last is None or first["q"] is None or last["q"] is None or np.linalg.norm(b)==0:
        out["diagnostic"]="Zero amplitude, unresolved discrete multiplier or non-decaying envelope."
        return out
    r=complex(*first["multiplier"])
    basis=r**np.arange(len(a))
    c=np.vdot(basis,a)/np.vdot(basis,basis)
    predicted=c*r**((late-early[0])/STEP)
    early_error=np.linalg.norm(a-c*basis)/np.linalg.norm(a)
    late_error=np.linalg.norm(b-predicted)/np.linalg.norm(b)
    ratio=np.sqrt(np.mean(abs(b)**2)/np.mean(abs(a)**2))
    span=(late[-1]-early[0])*first["gamma_c_per_um"]
    delta_w=abs(first["wavelength_nm"]-last["wavelength_nm"])
    delta_q=abs(first["q"]/last["q"]-1)
    controls={
        "training_and_holdout_positive_registered_band_and_Q":all(LIMIT["fit_wavelength_nm"][0]<=p["wavelength_nm"]<=LIMIT["fit_wavelength_nm"][1]
            and LIMIT["q_range"][0]<=p["q"]<=LIMIT["q_range"][1] for p in (first,last)),
        "late_amplitude":ratio>=LIMIT["min_late_to_early_rms"],"record_duration":span>=LIMIT["min_observed_amplitude_lifetimes"],
        "early_L2":early_error<=LIMIT["training_relative_L2_max"],"heldout_L2":late_error<=LIMIT["heldout_relative_L2_max"],
        "time_wavelength":delta_w<=LIMIT["early_late_wavelength_shift_nm_max"],"time_Q":delta_q<=LIMIT["early_late_Q_relative_max"],
    }
    out.update(qualified=all(controls.values()),checks=controls,early_relative_L2=early_error,
               heldout_relative_L2=late_error,late_to_early_rms=ratio,observed_amplitude_lifetimes=span,
               early_heldout_wavelength_difference_nm=delta_w,early_heldout_Q_relative_difference=delta_q,
               heldout_predictions=complex_pairs(predicted))
    return out


def channel(t,field):
    if np.ndim(t)!=1 or field.shape!=t.shape or not np.isfinite(field).all() or not np.all(np.diff(t)>0):
        raise ValueError("A complete finite chronologically ordered native signal is required.")
    by_width={str(width):one_width(t,field,width) for width in CENTERS["sigma_um_c"]}
    accepted=all(p["qualified"] for p in by_width.values())
    estimates=[s["early_estimate"] for s in by_width.values()]
    out=dict(qualified=False,widths=by_width)
    if any(a is None or a['q'] is None for a in estimates):return out
    wl=np.array([a["wavelength_nm"] for a in estimates]);qs=np.array([a["q"] for a in estimates])
    dw=np.ptp(wl);dq=np.ptp(qs)/np.median(qs)
    out.update(qualified=accepted and dw<=LIMIT["across_width_wavelength_shift_nm_max"] and dq<=LIMIT["across_width_Q_relative_max"],
        across_width_wavelength_span_nm=dw,across_width_Q_relative_span=dq,early_wavelength_range_nm=[min(wl),max(wl)],early_Q_range=[min(qs),max(qs)])
    return out


def manufactured():
    t=np.arange(0,3200,.17)
    def pole(wavelength_nm,q,phase=0):
        f=1000/wavelength_nm
        return np.exp(1j*phase-np.pi*f*t/q-2j*np.pi*f*t)
    examples={
        "single_blue_real":(pole(1546.2,925,.4).real,True,1546.2,925),
        "single_red_complex":(pole(1555.4,1170,-.23),True,1555.4,1170),
        "comparable_doublet":(pole(1546.2,925,.4)+.83*pole(1548.2,1250,-.95),False,None,None),
        "missing_signal":(np.zeros(len(t)),False,None,None),
        "well_separated_contaminant":(pole(1546.2,925,.4)+.2*pole(1490,900,-1.1),True,1546.2,925),
    }
    report={}
    for name,(a,expected,wavelength,q) in examples.items():
        measurement=channel(t,a)
        if measurement["qualified"]!=expected:raise ValueError("Manufactured control failed: "+name)
        summary={k:v for k,v in measurement.items() if k!="widths"}
        if expected:
            if (max(abs(v-wavelength) for v in measurement["early_wavelength_range_nm"])>.01
                    or max(abs(v/q-1) for v in measurement["early_Q_range"])>.01):
                raise ValueError("Manufactured pole frequency/sign or damping scale differs: "+name)
        summary["heldout_L2_by_width"]={key:value.get("heldout_relative_L2") for key,value in measurement["widths"].items()}
        summary["expected_qualification"]=expected;report[name]=summary
    return report


def native(data,poles,outdir,mesh,pos,scale):
    name=key(mesh,pos,scale);m,raw=read(data,name)
    case_path=poles/(name+"-case.json");orig=json.loads(case_path.read_bytes())
    if orig["native_raw_sha256"]["device"]!=m["arrays_sha256"]:raise ValueError("Native and registered linewidth cases differ.")
    trace=read_signals(raw);t=trace["t"];a=trace["signals"]
    results={part:channel(t,a[:,i]) for i,part in enumerate(CHANNELS)}
    subsets=[]
    if results[CHANNELS[-1]]["qualified"]:
        spatial=[part for part in CHANNELS[:-1] if results[part]["qualified"]]
        for count in (3,2):
            for names in combinations(spatial,count):
                members=[*names,CHANNELS[-1]]
                wavelengths=[x for n in members for x in results[n]["early_wavelength_range_nm"]]
                qs=[x for n in members for x in results[n]["early_Q_range"]]
                freq_nm=np.median(wavelengths);q=np.median(qs)
                p=orig["window_DFT_half_max"][-1]
                dw=np.ptp(wavelengths);dq=np.ptp(qs)/q
                peak_difference=abs(freq_nm-1000*p["peak_um"]);width_q=None if p["q"] is None else abs(q/p["q"]-1)
                passed=(dw<=LIMIT["cross_channel_wavelength_span_nm_max"] and dq<=LIMIT["cross_channel_Q_relative_span_max"]
                        and peak_difference<=LIMIT["peak_registration_nm_max"] and width_q is not None
                        and width_q<=LIMIT["linewidth_Q_relative_max"] and orig["standalone_FWHM_qualified"])
                subsets.append(dict(channels=members,wavelength_nm=freq_nm,q=q,spread_nm=dw,relative_Q_spread=dq,
                    unshifted_peak_difference_nm=peak_difference,linewidth_Q_relative_difference=width_q,qualified=passed))
    report=dict(native_sha256=m["arrays_sha256"],original_case_sha256=digest(case_path),
        source_sha256=digest(__file__),protocol_sha256=digest(PROTOCOL),signal_gates=results,
        coincidence_attempts=subsets,any_supplemental_consensus=any(v["qualified"] for v in subsets),
        original_joint_harminv_linewidth_pass=orig["loaded_Q_optical_time_and_frequency_qualified"])
    outdir.mkdir(exist_ok=True,parents=True)
    target=outdir/(name+".json")
    serialized=json.dumps(finite_json(report),indent=2,allow_nan=False)+"\n"
    if target.exists() and target.read_text()!=serialized:raise ValueError("Existing supplemental receipt differs: "+name)
    if not target.exists():target.write_text(serialized)


def combine(data,poles,outdir,output):
    names={f.stem for f in data.glob("r*-t*.json") if "reference" not in f.name and f.stem.endswith(("-t1","-t2"))}
    if not all(key(i,p) in names for i in (20,24) for p in ("zero","plus-half","minus-half")):
        raise ValueError("All six native primary ring positions must be present.")
    rows={}
    for name in sorted(names):
        mesh,role,scale=name.split("-",1)[0][1:],name.split("-",1)[1].rsplit("-",1)[0],name.rsplit("-",1)[1][1:]
        native(data,poles,outdir,int(mesh),role,int(scale))
        path=outdir/(name+".json");r=json.loads(path.read_bytes())
        rows[name]=dict(per_channel={ch:{"qualified":c["qualified"],"early_wavelength_range_nm":c.get("early_wavelength_range_nm"),
            "early_Q_range":c.get("early_Q_range"),"widths":{w:{k:v for k,v in value.items() if k not in ("early_envelope","heldout_envelope","heldout_predictions")} for w,value in c["widths"].items()}}
            for ch,c in r["signal_gates"].items()},coincidence_attempts=r["coincidence_attempts"],supplemental=r["any_supplemental_consensus"],
            original_joint_harminv_linewidth_pass=r["original_joint_harminv_linewidth_pass"],
            raw_native_sha256=r["native_sha256"],individual_envelopes_sha256=digest(path),
            local_gates_file=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path))
    report=dict(protocol_sha256=digest(PROTOCOL),source_sha256=digest(__file__),manufactured=manufactured(),cases=rows,
                scope="The second disjoint interval tests predicted signed field amplitudes. Passing behavior is conditional on the selected time windows and bandwidth. Failing behavior alone cannot distinguish real split modes from a background, leakage or numerical/model error.")
    output.write_text(json.dumps(finite_json(report),separators=(',',':'),allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="action",required=True)
    sub.add_parser("manufactured")
    for action in ("case","combine"):
        q=sub.add_parser(action)
        for field in ("data","poles","outdir"):q.add_argument("--"+field,type=Path,required=True)
        if action=="case":
            q.add_argument("--mesh",type=int,choices=(20,24),required=True)
            q.add_argument("--position",choices=("zero","plus-half","minus-half"),required=True)
            q.add_argument("--scale",type=int,choices=(1,2),default=1)
        else:q.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.action=="manufactured":print(json.dumps(finite_json(manufactured()),indent=2))
    elif args.action=="case":native(args.data.resolve(),args.poles.resolve(),args.outdir.resolve(),args.mesh,args.position,args.scale)
    else:combine(args.data.resolve(),args.poles.resolve(),args.outdir.resolve(),args.output)
