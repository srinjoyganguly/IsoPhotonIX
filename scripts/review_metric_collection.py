"""Separate extra upper support at the old time from extra time on the wider plane."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import metric_collection as experiment
from scripts import reduce_metric_collection as crop
from scripts.check_metric_etch import read
from scripts.measure_finite_metric import array_sha, sha
from scripts.metric_etch_receiver import transfer
from scripts.metric_etch_refinement import CONTROL, REFINED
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
    if gaps[-1]!=70000 or gaps[i-3:i-1].tolist()!=[43334,46667]:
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
    fixed=fixed_comparison(a["common"],b["common"])
    joint={k:np.logical_and(native[k],fixed[k]).tolist() for k in ("power_pass","phase_pass")}
    return dict(direct=native,common_20nm=fixed,joint=joint)


def analyze(root):
    folder=root/"collection"/experiment.STUDY
    plan=read(root/"collection"/"preflight.json")
    record=read(folder/"spectrum.json")
    if reduce(folder/"native",20)!=record or plan["protocol_sha256"]!=sha(experiment.PROTOCOL):
        raise ValueError("Full native reduction or registration changed")
    parent,original,basis=crop.registered(root)
    _,control,coarse_basis=crop.registered(root,CONTROL)
    coarse=view(control,coarse_basis,None)
    del control
    wide=native_pair(folder/"native","tidy3d",20,"gpu","run","mirror-y")
    if array_sha(basis)!=record["receiver_sha256"]:
        raise ValueError("Guide receiver changed")
    times={}
    intersections={}
    for role,(meta,coords) in wide.items():
        if meta!=record["native"][role]:
            raise ValueError("Stale spectrum")
        path,delta=experiment.check_native(root,meta,coords)
        times[role]=clock(folder,role,meta,horizons=experiment.END_FS,protocol=experiment.PROTOCOL)
        before,fields=original[role]
        n=len(before["window_fs"])
        if meta["window_fs"][:n]!=before["window_fs"]:
            raise ValueError("Common clock differs")
        receipt=read(folder/(role+"-intersection.json"))
        w=meta["performance"]["measured_windows"][n-1]
        if (receipt["original_sha256"]!=sha(path) or receipt["end"]!=before["executed_steps"]
                or receipt["window_sha256"]!=w["sha256"] or receipt["added_cells"]!=delta
                or plan["stage"][role]["metadata"]["worker_sha256"]!=meta["worker_sha256"]):
            raise ValueError("Changed prefix receipt")
        checks=intersection(fields,coords,delta)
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
                replay=read(root/"collection"/"replay.json"),wavelength_um=record["wavelength_um"],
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
