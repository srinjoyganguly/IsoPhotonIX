"""Separate propagating on a larger grid from integrating a wider measured plane."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import metric_transverse as trial
from scripts import review_metric_collection as prior
from scripts.calibrate_finite_grating import normal_flux,return_window_status
from scripts.check_metric_etch import read
from scripts.measure_finite_metric import sha, array_sha
from scripts.qualify_finite_metric import native_pair,spectral,sdk_basis
from scripts.reduce_metric_collection import edge_lengths,gauge,registered
from scripts.reduce_metric_etch import clock


def restrict(pair, edges):
    """Select identical measured y nodes. Recompute the quadrature at the cut edges."""
    result={}
    for role,(meta,fields) in pair.items():
        new=fields["upper_y_edges_um"]
        n=trial.WIDE
        if fields["upper"].shape[-2]!=len(new)-1:
            raise ValueError("Detector coverage differs from stored coordinates")
        np.testing.assert_array_equal(new[n:-n],edges)
        result[role]=(meta,dict(fields,upper=fields["upper"][...,n:-n,:],upper_y_edges_um=edges))
    return result


def settle(pair,basis):
    """Recheck the endpoint DFT and each 60 fs energy tail on the selected aperture."""
    ref,device=(pair[k] for k in ("reference","device"))
    tails={}
    for role,(m,f) in pair.items():
        tails[role]=prior.verify_tail(m,f,len(m["window_fs"]),m["duration"])
    mr,r=ref
    md,d=device
    v=r["upper"][-3:,...,0]*np.sqrt(edge_lengths(r,{}))
    def norm(field):
        return np.sqrt(np.sum(abs(field.astype(complex))**2,axis=(2,3,4)))
    drift=np.max(norm(np.diff(v,axis=0))/norm(v[1:]),axis=0)
    def changes(series):
        return np.max(abs(np.diff(series,axis=0)),axis=1)/np.max(abs(series[1:]),axis=1)
    incident=changes(np.stack([-normal_flux(a,1.) for a in v]))
    short={"reference":(mr,dict(r,upper=r["upper"][-1:])),
           "device":(md,dict(d,upper=d["upper"][-3:],output=d["output"][-3:]))}
    result=spectral(short,basis)
    guide=changes(result["s21"])
    gate=return_window_status(result["s11"],drift)
    ok=(all(tails.values()) and max(drift)<=.002 and max(incident)<.002
        and max(guide)<.002 and all(gate["amplitude_qualified"]))
    return dict(qualified=bool(ok),tail=tails,incident_drift=drift.tolist(),
                incident_steps=incident.tolist(),guide_steps=guide.tolist(),return_gate=gate)


def controls(root):
    path=trial.parent.PROTOCOL.with_name("finite-fiber-collection.json.gz")
    if sha(path)!=read(trial.PROTOCOL)["control"]["report"]:
        raise ValueError("Changed original comparison")
    report=json.loads(gzip.decompress(path.read_bytes()))
    for role in ("reference","device"):
        trial.control(root,role)
    _,control,coarse_basis=registered(root,prior.CONTROL)
    coarse=prior.view(control,coarse_basis,None)
    del control
    original=native_pair(root/"collection"/trial.parent.STUDY/"native","tidy3d",20,"gpu","run","mirror-y")
    basis,_=sdk_basis(original["device"][1])
    if array_sha(basis)!=report["receiver_sha256"]:
        raise ValueError("Different TE0 receiver")
    old=original["reference"][1]
    delta=len(old["upper_x_edges_um"])-len(coarse["top"][0])
    anchor=prior.old_aperture_gauge(original,delta)
    observed=prior.epoch(original,basis,anchor,settle(original,basis),coarse)
    saved=report["at_2520"]
    for key in ("power","incident_power","guide_time_phase_qualified","temporal_aperture_power_qualified"):
        np.testing.assert_allclose(observed[key],saved[key],atol=1e-11,rtol=0)
    for key in ("s11","s21"):
        np.testing.assert_allclose(*[prior.crop.complex_history(v["spectrum"][key])
                                     for v in (observed,saved)],atol=1e-11,rtol=0)
    return report,observed,basis,coarse,delta,old["upper_y_edges_um"]


def analyze(root):
    report,base,basis,coarse,delta,edges=controls(root)
    folder=root/"transverse"/trial.STUDY
    stored=read(folder/"spectrum.json")
    if prior.reduce(folder/"native",20)!=stored:
        raise ValueError("Stale device spectrum")
    plan=read(folder.parent/"preflight.json")
    wide=native_pair(folder/"native","tidy3d",20,"gpu","run","mirror-y")
    times={}
    for role,(meta,raw) in wide.items():
        before=trial.check_native(root,meta,raw)
        pre=plan[role]
        if pre["control_sha256"]!=sha(before) or any(meta[k]!=pre["metadata"][k] for k in
                ("worker_sha256","epsilon_sha256","study_implementation_sha256","study_dispatch_sha256")):
            raise ValueError("Changed preflight")
        times[role]=clock(folder,role,meta,horizons=trial.END_FS,protocol=trial.PROTOCOL)
        times[role]["intervals"]=[dict(start=row["start"],end=row["end"],sha256=row["sha256"],
            **{k:row["performance"][k] for k in ("acquisition_id","compile_seconds",
               "synchronized_step_seconds","cuda_event_elapsed_seconds")})
            for row in meta["performance"]["measured_windows"]]
        prior.check_duration(wide,basis,role,len(meta["window_fs"]),meta["duration"])
    if (stored["commercial_reference_sha256"]!=report["vendor_sha256"] or
            stored["receiver_sha256"]!=array_sha(basis) or stored["wavelength_um"]!=report["wavelength_um"]):
        raise ValueError("Changed wavelengths, vendor or receiver")
    cropped=restrict(wide,edges)
    anchor=prior.old_aperture_gauge(cropped,delta)
    common=prior.epoch(cropped,basis,anchor,settle(cropped,basis),coarse)
    full=prior.epoch(wide,basis,anchor,settle(wide,basis),coarse)
    ratio=gauge(stored)/gauge({"common_physical_planes":anchor})
    for key,exponent in (("s11",2),("s21",1)):
        np.testing.assert_allclose(prior.crop.complex_history(full["spectrum"][key]),
            prior.crop.complex_history(stored["spectrum"][key])*ratio**exponent,atol=1e-11,rtol=0)
    def comparison(first,second):
        change=prior.contrast(first,second)
        change["budget"]=prior.collection_budget(first,second,report["vendor_power"])
        return change
    aperture=comparison(common,full)
    np.testing.assert_allclose(aperture["budget"]["guided_relative_change"],0,atol=1e-11)
    wall=read(folder/"acquisition-wall.json") if (folder/"acquisition-wall.json").exists() else None
    if wall and wall["spectrum_sha256"]!=sha(folder/"spectrum.json"):
        raise ValueError("Unrelated acquisition timing")
    return dict(protocol_sha256=sha(trial.PROTOCOL),review_sha256=sha(Path(__file__)),
        preflight_sha256=sha(folder.parent/"preflight.json"),spectrum_sha256=sha(folder/"spectrum.json"),
        timing=times,acquisition=wall,worker_sha256=wide["device"][0]["worker_sha256"],
        wavelength_um=report["wavelength_um"],vendor_power=report["vendor_power"],anchor=anchor,
        half_y_shape=wide["device"][0]["half_y_shape"],half_widths_um=[float(edges[-1]),
        float(wide["reference"][1]["upper_y_edges_um"][-1])],original=base,common=common,wide=full,
        domain=comparison(base,common),aperture=aperture)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    row=analyze(a.root.resolve())
    with a.output.open("xb") as f:
        f.write(gzip.compress(json.dumps(row,allow_nan=False,separators=(",",":")).encode(),mtime=0))
