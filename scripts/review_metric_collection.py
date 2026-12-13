"""Separate extra upper support at the old time from extra time on the wider plane."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import metric_collection as experiment
from scripts import reduce_metric_collection as crop
from scripts.calibrate_finite_grating import normal_flux, return_window_status
from scripts.check_metric_etch import read
from scripts.measure_finite_metric import array_sha, sha
from scripts.metric_etch_receiver import transfer
from scripts.metric_etch_refinement import CONTROL
from scripts.qualify_finite_metric import as_complex, native_pair, spectral
from scripts.reduce_finite_metric_device import reduce
from scripts.reduce_metric_etch import clock, compare
from scripts.run_metric_taper_refinement import arrivals


def changes(history, steps):
    """Signed, phase-referenced changes. Do not scale the 600 fs contrast to 120 fs."""
    gaps = np.asarray(steps)
    if history.shape!=(len(gaps),5) or np.any(np.diff(gaps)<=0):
        raise ValueError("Missing or misordered samples")
    i, = np.flatnonzero(gaps==53334)
    if (gaps[i-3:i-1].tolist()!=[43334,46667]
            or gaps[i+1:].tolist()!=[56667,60000,63334,66667,70000]):
        raise ValueError("Original late interval or endpoint changed")
    return dict(late_1560_1680=as_complex(history[i-2]-history[i-3]),
                extension=as_complex(history[-1]-history[i]),
                after_1920=as_complex(np.diff(history[i:],axis=0)))


def intersection(old,wide,delta):
    """Test the actual arrays at all common times and in each bin."""
    if delta<1:
        raise ValueError("Expected extra measured support")
    result={}
    for key in ("upper","output"):
        if key not in old:
            continue
        a=old[key]
        b=wide[key][:len(a)]
        if key=="upper":
            b=b[:,:,:,delta:]
        if a.shape!=b.shape:
            raise ValueError("Common aperture shape changed")
        errs=np.array([[experiment.relative(x,y) for x,y in zip(s,t,strict=True)]
                       for s,t in zip(a,b,strict=True)])
        result[key]=dict(bitwise_equal=bool(np.array_equal(a,b)),max_over_time=errs.max(axis=0).tolist(),
                         aggregate_endpoint=experiment.relative(a[-1],b[-1]),
                         endpoint=errs[-1].tolist(),passed=(errs.max(axis=0)<=1e-5).tolist())
    return result


def prefix(pair,n):
    mr,r=pair["reference"]
    md,d=pair["device"]
    if not 3<=n<=len(d["output"]):
        raise ValueError("Three full windows required")
    limited={key:d[key][:n] for key in ("output","upper","energy_history")}
    return {"reference":(mr,r),"device":(dict(md,window_fs=md["window_fs"][:n]),dict(d,**limited))}


def view(pair,basis,g):
    ref,dev=(pair[k][1] for k in ("reference","device"))
    return dict(top=(ref["upper_x_edges_um"],ref["upper_y_edges_um"]),incident=ref["upper"][-1,...,0].astype(complex),
                y=dev["port_y_edges_um"],z=dev["port_z_edges_um"],mode=basis,gauge=g,
                fields=dev["output"][-3:,:,:,0].astype(complex))


def receiver(pair,basis,g,coarse,qualified):
    a,stable,phase=transfer(view(pair,basis,g),coarse)
    return dict(amplitude=as_complex(a),power=(abs(a)**2).tolist(),
                qualified=(stable & qualified["temporal_aperture_power_qualified"]).tolist(),
                phase_valid=(phase & qualified["guide_time_phase_qualified"]).tolist())


def fixed_comparison(a,b):
    first,last=(crop.complex_history(r["amplitude"]) for r in (a,b))
    ok=np.logical_and(a["qualified"],b["qualified"])
    phase=ok & a["phase_valid"] & b["phase_valid"]
    dp=100*(abs(last)**2-abs(first)**2)
    angle=np.angle(last*first.conj())
    return dict(power_delta_pp=dp.tolist(),power_available=ok.tolist(),power_pass=(ok & (abs(dp)<=1)).tolist(),
                phase_delta_rad=[float(x) if active else None for x,active in zip(angle,phase,strict=True)],
                phase_available=phase.tolist(),phase_pass=(phase & (abs(angle)<=.1)).tolist())


def collection_budget(before,after,vendor):
    """Isolate incident normalization from actual outgoing guide power.

    The minimum change is conditional on the guide numerator staying fixed.
    It is not an estimate of incident power outside the simulated domain.
    """
    p,q=(np.asarray(r["power"]) for r in (before,after))
    a,b=(np.asarray(r["incident_power"]) for r in (before,after))
    if not all(np.all(np.isfinite(v) & (v>0)) for v in (p,q,a,b)):
        raise ValueError("Expected positive guide and incident powers")
    normalization=100*p*(a/b-1)
    numerator=100*(q*b-p*a)/b
    np.testing.assert_allclose(normalization+numerator,100*(q-p),rtol=0,atol=1e-12)
    return dict(incident_relative_change=(b/a-1).tolist(),guided_relative_change=(q*b/(p*a)-1).tolist(),
                incident_contribution_pp=normalization.tolist(),guided_contribution_pp=numerator.tolist(),
                extra_incident_fraction_to_upper_limit=np.maximum(p/(np.asarray(vendor)+.02)-1,0).tolist())


def verify_tail(meta,raw,count,decision):
    """Recompute the three 60 fs energy tails on the measured detector clock."""
    times=raw["energy_time_fs"]
    if not 3<=count<=len(meta["window_fs"]) or np.any(np.diff(times)<=0):
        raise ValueError("Insufficient or nonmonotone energy samples")
    tails=[]
    for j in range(count-3,count):
        used=times<meta["window_fs"][j]
        trace=raw["energy_history"][j][used]
        if not trace.size or not np.isfinite(trace).all() or np.max(trace)<=0:
            raise ValueError("Invalid measured energy history")
        last=times[used][-1]
        tails.append(float(np.max(trace[times[used]>=last-60])/np.max(trace)))
    np.testing.assert_allclose(tails,decision["energy_tail_fractions"],rtol=1e-12,atol=0)
    passed=max(tails[-2:])<1e-4 and meta["window_fs"][count-2]>meta["source_ends_fs"]
    if decision["qualified"] and not passed:
        raise ValueError("Ineligible energy decay")
    return passed


def check_duration(pair,basis,role,count,decision):
    """Rebuild the archived DFT stopping decision, including the original-duration checkpoint."""
    meta,raw=pair[role]
    energy=verify_tail(meta,raw,count,decision)
    mr,ref=pair["reference"]
    if role=="reference":
        v=ref["upper"][count-3:count,...,0]*np.sqrt(crop.edge_lengths(ref,{}))
        def norm(x):
            return np.sqrt(np.sum(abs(x.astype(complex))**2,axis=(2,3,4)))
        drift=np.max(norm(np.diff(v,axis=0))/norm(v[1:]),axis=0)
        series=np.stack([-normal_flux(x,1.) for x in v])
        info={"max_incident_relative_l2":drift.tolist()}
        acceptable=max(drift)<=.002
        key="relative_power_changes"
    else:
        last={k:raw[k][count-3:count] for k in ("upper","output")}
        obs=spectral({"reference":(mr,dict(ref,upper=ref["upper"][-1:])),
                      "device":(meta,dict(raw,**last))},basis)
        series=obs["s21"]
        gate=return_window_status(obs["s11"],mr["duration"]["max_incident_relative_l2"])
        info={"return_gate":gate,"normalization_reference_sha256":mr["raw_sha256"]}
        acceptable=all(gate["amplitude_qualified"])
        key="relative_guide_changes"
    steps=np.max(abs(np.diff(series,axis=0)),axis=1)/np.max(abs(series[1:]),axis=1)
    info[key]=steps.tolist()
    info["qualified"]=bool(energy and acceptable and max(steps)<.002)
    if any(decision[k]!=v for k,v in info.items()):
        raise ValueError("Duration decision differs from measured fields")


def profile_log(memory,worker):
    """Retain setup and one-step memory measurements separately from physical runs."""
    stages={}
    for case in ("compact-mirror-y-40nm","compact-mirror-y-20nm","tidy3d-mirror-y-40nm","tidy3d-mirror-y-20nm"):
        for role in ("reference","device"):
            for stage in (("plan",) if case=="tidy3d-mirror-y-20nm" else ("plan","probe")):
                name=f"{case}-{role}-{stage}-gpu"
                file=memory/(name+".json")
                m=read(file)
                tel=read(memory/(name+"-telemetry.json"))
                steps=int(stage=="probe")
                if (tel["native_report_sha256"]!=sha(file) or not tel["all_native_steps_observed"]
                        or m["protocol_sha256"]!=sha(experiment.PROTOCOL) or m["worker_sha256"]!=worker
                        or m["physical_study"]!=experiment.STUDY or m["requested_target"]!="gpu"
                        or m["role"]!=role or m["measured_stage"]!=stage or m["executed_steps"]!=steps
                        or f'{m["geometry"]}-{m["domain"]}-{m["local_tooth_nm"]}nm'!=case):
                    raise ValueError("Unverified memory profile")
                entry=dict(receipt_sha256=sha(file),shape=m["half_y_shape"],steps=steps,
                           board_peak_mib=tel["telemetry"]["global_peak_mib"])
                if steps:
                    p=m["performance"]
                    if (p["steps"]!=1 or p["platform"]!="gpu" or p["device"]!=m["actual_execution_device"]
                            or p["grid_shape"]!=m["half_y_shape"] or not p["cuda_event_elapsed_seconds"]>0):
                        raise ValueError("Invalid probe placement or time")
                    entry["performance"]=p
                stages[name]=entry
    return stages


def old_aperture_gauge(pair,delta):
    mr,r=pair["reference"]
    from scripts.metric_gaussian_phase import signs
    # The anchor is evaluated on the original domain, with the actual new reference.
    reduced=dict(r,upper=r["upper"][-1:,:,:,delta:],upper_x_edges_um=r["upper_x_edges_um"][delta:])
    _,_,g=signs(dict(pair,reference=(mr,reduced)),{"s11":np.ones(5),"s21":np.ones(5)},3.6)
    return g


def epoch(pair,basis,anchor,duration,coarse):
    _,r=pair["reference"]
    _,d=pair["device"]
    # Reapply the primary crop tests and independent time checks at this endpoint.
    last={"reference":(None,dict(r,upper=r["upper"][-1:])),
          "device":(None,dict(d,upper=d["upper"][-1:],output=d["output"][-1:]))}
    full=spectral(last,basis)
    options=[.05,.1]
    for key in ("port_y","port_z","upper_x","upper_y"):
        x=d[key+"_edges_um"]
        for count in (1,2):
            options.append({key:(x[count]-x[0],x[-1]-x[-1-count])})
    delta=[]
    for option in options:
        s=spectral(last,basis,option)
        delta.append([abs(s[k][-1]-full[k][-1]) for k in ("power","s11")])
    dp,dr=np.max(delta,axis=0)
    gate=(dp<=.005) & (dr<=.001) & duration["qualified"] & pair["reference"][0]["duration"]["qualified"]
    primary=dict(temporal_aperture_power_qualified=gate,common_physical_planes=anchor,
                 phase_anchor_qualified=anchor["phase_anchor_qualified"])
    row=crop.sensitivity(primary,pair,basis,{})
    row.update(duration=duration,max_crop_power=dp.tolist(),max_crop_return=dr.tolist(),
               common=receiver(pair,basis,crop.gauge(primary),coarse,row),
               vendor=crop.vendor(row["power"],read(experiment.PARENT)["vendor_power"],row["temporal_aperture_power_qualified"]))
    return row


def contrast(a,b):
    native=compare(a,b)
    native["power_available"]=np.logical_and(a["temporal_aperture_power_qualified"],
                                              b["temporal_aperture_power_qualified"]).tolist()
    native["guide_phase_delta_rad"]=[v if eligible else None for v,eligible in
        zip(native["guide_phase_delta_rad"],native["phase_available"],strict=True)]
    fixed=fixed_comparison(a["common"],b["common"])
    joint={k:np.logical_and(native[k],fixed[k]).tolist() for k in ("power_pass","phase_pass")}
    return dict(direct=native,common_20nm=fixed,joint=joint)


def analyze(root):
    folder=root/"collection"/experiment.STUDY
    plan=read(root/"collection"/"preflight.json")
    record=read(folder/"spectrum.json")
    if reduce(folder/"native",20)!=record or plan["protocol_sha256"]!=sha(experiment.PROTOCOL):
        raise ValueError("Full native reduction or registration changed")
    replay=crop.replay(root)
    if replay!=read(root/"collection"/"replay.json"):
        raise ValueError("Original physical inset replay changed")
    parent,original,basis=crop.registered(root)
    _,control,coarse_basis=crop.registered(root,CONTROL)
    coarse=view(control,coarse_basis,None)
    del control
    wide=native_pair(folder/"native","tidy3d",20,"gpu","run","mirror-y")
    if (array_sha(basis)!=record["receiver_sha256"] or parent["wavelength_um"]!=record["wavelength_um"]
            or parent["commercial_reference_sha256"]!=record["commercial_reference_sha256"]
            or parent["vendor_guide_power"]!=record["vendor_guide_power"]):
        raise ValueError("Guide receiver, wavelength or reference changed")
    times={}
    intersections={}
    for role,(meta,coords) in wide.items():
        if meta!=record["native"][role]:
            raise ValueError("Stale spectrum")
        path,delta=experiment.check_native(root,meta,coords)
        times[role]=clock(folder,role,meta,horizons=experiment.END_FS,protocol=experiment.PROTOCOL)
        times[role]["intervals"]=[dict(start=w["start"],end=w["end"],sha256=w["sha256"],
            **{k:w["performance"][k] for k in ("acquisition_id","compile_seconds",
               "synchronized_step_seconds","cuda_event_elapsed_seconds")})
            for w in meta["performance"]["measured_windows"]]
        before,fields=original[role]
        n=len(before["window_fs"])
        if meta["window_fs"][:n]!=before["window_fs"]:
            raise ValueError("Common clock differs")
        receipt=read(folder/(role+"-intersection.json"))
        w=meta["performance"]["measured_windows"][n-1]
        planned=plan["stage"][role]
        if (planned["control_sha256"]!=sha(path) or planned["added_cells"]!=delta
                or receipt["original_sha256"]!=sha(path) or receipt["end"]!=before["executed_steps"]
                or receipt["window_sha256"]!=w["sha256"] or receipt["added_cells"]!=delta
                or plan["stage"][role]["metadata"]["worker_sha256"]!=meta["worker_sha256"]):
            raise ValueError("Changed prefix receipt")
        checks=intersection(fields,coords,delta)
        check_duration(wide,basis,role,n,receipt["duration"])
        check_duration(wide,basis,role,len(meta["window_fs"]),meta["duration"])
        if (receipt["relative_l2"]!={k:v["aggregate_endpoint"] for k,v in checks.items()}
                or not all(0<=v<=1e-5 for v in receipt["relative_l2"].values())):
            raise ValueError("Ineligible intersection receipt")
        intersections[role]=dict(checkpoint=receipt,common=checks)
        if not all(all(v["passed"]) for v in checks.values()):
            raise ValueError("Non-equivalent intersection, withhold attribution")
    wall=read(folder/"acquisition-wall.json") if (folder/"acquisition-wall.json").exists() else None
    if wall and wall["spectrum_sha256"]!=sha(folder/"spectrum.json"):
        raise ValueError("Different acquisition timing")
    anchor=old_aperture_gauge(wide,delta)
    new_gauge=crop.gauge({"common_physical_planes":anchor})
    ratio=crop.gauge(record)/new_gauge
    anchor["full_support_minus_fixed_rad"]=np.angle(ratio).tolist()
    anchor["fixed_minus_parent_rad"]=np.angle(new_gauge*crop.gauge(parent).conj()).tolist()
    full=record["spectrum"]
    guide=crop.complex_history(full["guide_history"])*ratio
    back=crop.complex_history(full["return_history"])*ratio**2
    md=wide["device"][0]
    n=len(parent["native"]["device"]["window_fs"])
    old_common=receiver(original,basis,crop.gauge(parent),coarse,parent)
    parent["common"]=old_common
    at_1920=epoch(prefix(wide,n),basis,anchor,intersections["device"]["checkpoint"]["duration"],coarse)
    at_2520=epoch(wide,basis,anchor,md["duration"],coarse)
    for row,j in ((at_1920,n-1),(at_2520,-1)):
        for key,v in (("s11",back),("s21",guide)):
            np.testing.assert_allclose(crop.complex_history(row["spectrum"][key]),v[j],rtol=0,atol=1e-11)
    return dict(protocol_sha256=sha(experiment.PROTOCOL),review_sha256=sha(Path(__file__)),
                spectrum_sha256=sha(folder/"spectrum.json"),preflight_sha256=sha(root/"collection"/"preflight.json"),
                replay=replay,wavelength_um=record["wavelength_um"],vendor_power=record["vendor_guide_power"],
                vendor_sha256=record["commercial_reference_sha256"],profiles=profile_log(folder/"memory",md["worker_sha256"]),
                reference_duration=wide["reference"][0]["duration"],
                collection_budget=collection_budget(replay["control"],at_1920,record["vendor_guide_power"]),
                source_eh_sha256=md["source_eh_sha256"],delay_sha256=md["source_delay_sha256"],
                epsilon_sha256=md["epsilon_sha256"],receiver_sha256=record["receiver_sha256"],
                worker_sha256=md["worker_sha256"],fdtdx=md["fdtdx_version"],jax=md["jax_version"],
                half_y_shape=md["half_y_shape"],timings=times,acquisition=wall,
                x_edges_um=wide["reference"][1]["upper_x_edges_um"][[0,delta,-1]].tolist(),
                intersections=intersections,old_common=old_common,anchor=anchor,
                full_support_anchor=record["common_physical_planes"],at_1920=at_1920,at_2520=at_2520,
                aperture=contrast(parent,at_1920),duration=contrast(at_1920,at_2520),
                window_fs=md["window_fs"],guide_increments=changes(guide,md["native_index_windows"]),
                return_increments=changes(back,md["native_index_windows"]),
                arrivals=arrivals(record,folder/"native/tidy3d-mirror-y-20nm-reference-run-gpu.npz"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    result=analyze(args.root)
    with args.output.open("xb") as f:
        f.write(gzip.compress(json.dumps(result,separators=(",",":"),allow_nan=False).encode(),mtime=0))
