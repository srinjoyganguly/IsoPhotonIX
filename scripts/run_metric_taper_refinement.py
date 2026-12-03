"""Run and evaluate the axial-grid-only taper study against the original 20 nm grating."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.acquire_metric_study import acquire
from scripts.measure_finite_metric import sha
from scripts.measure_metric_delayed_return import complex_history
from scripts.metric_taper_refinement import PROTOCOL,STUDY


def registered_inputs(baseline, preflight):
    registration=json.loads(PROTOCOL.read_bytes())
    device=baseline/"full-exact/tidy3d-mirror-y-20nm-device-run-gpu.json"
    nominal=json.loads(device.read_bytes())
    check=json.loads(preflight.read_bytes())
    if (nominal["raw_sha256"]!=registration["original_20nm_device_archive_sha256"] or
        nominal["raw_sha256"]!=sha(device.with_suffix(".npz")) or check["protocol_sha256"]!=sha(PROTOCOL) or
        check["native_host_constructions"]["refined"]["half_y_shape"]!=registration["candidate_mesh_shape"]):
        raise ValueError("Original native device or full taper-grid preflight differs from the preregistration")
    if sha(Path(__file__).with_name("measure_metric_taper_dispersion.py"))!=registration["prediction_script_sha256"]:
        raise ValueError("The registered independent phase prediction implementation differs")
    return registration,nominal


def diagnostics(coarse,fine,predicted):
    def coeff(obj,name):
        return complex_history(obj["spectrum"][name])
    s11,old11=coeff(fine,"s11"),coeff(coarse,"s11")
    s21,old21=coeff(fine,"s21"),coeff(coarse,"s21")
    phase=np.angle(s21*old21.conj())
    residual=np.angle(np.exp(1j*(phase-np.asarray(predicted))))
    available=np.array(coarse["phase_anchor_qualified"]) & np.array(fine["phase_anchor_qualified"])
    eligible=available & coarse["guide_time_phase_qualified"] & fine["guide_time_phase_qualified"]
    if eligible.size!=5:raise ValueError("The registered signed study requires exactly five wavelengths")
    count=int(np.count_nonzero(eligible & (abs(residual)<=.35)))
    rms=lambda v:float(np.sqrt(np.mean(v[eligible]**2))) if np.any(eligible) else None
    p0,p1=rms(phase),rms(residual)
    settled=np.asarray(coarse["temporal_aperture_power_qualified"]) & fine["temporal_aperture_power_qualified"]
    dp=100*(np.asarray(fine["native_power"])-coarse["native_power"])
    return {"phase_change_rad":phase.tolist(),"predicted_phase_rad":np.asarray(predicted).tolist(),
            "measured_minus_model_principal_rad":residual.tolist(),"phase_eligible":eligible.tolist(),
            "predicted_residual_within_0p35rad_count":count,
            "model_RMS_residual_rad":p1,"zero_prediction_RMS_residual_rad":p0,
            "axial_dispersion_attribution_qualified":bool(count>=4 and p0 is not None and p1<.5*p0),
            "native_guide_power_delta_pp":dp.tolist(),"native_complex_return_change_magnitude":abs(s11-old11).tolist(),
            "native_guide_power_spatial_gate":(settled&(abs(dp)<=1)).tolist(),
            "native_guide_phase_spatial_gate":(eligible&settled&(abs(phase)<=.1)).tolist()}


def analyze(baseline,parent,registration,nominal):
    study=parent/STUDY;native=study/"native"
    case=baseline/"portable-execution/tidy3d-20/spectrum.json"
    original=json.loads(case.read_bytes());finer=json.loads((study/"spectrum.json").read_bytes())
    stage_meta={}
    for role in ("reference","device"):
        stem=f"tidy3d-mirror-y-20nm-{role}-run-gpu"
        f=native/(stem+".json");m=json.loads(f.read_bytes())
        if (m["protocol_sha256"]!=sha(PROTOCOL) or m["physical_study"]!=STUDY or m["requested_target"]!="gpu" or
            m["raw_sha256"]!=sha(f.with_suffix(".npz"))):
            raise ValueError("Study does not contain the requested original CUDA fields")
        oldpath=baseline/"full-exact"/(stem+".json");old=json.loads(oldpath.read_bytes())
        for k in ("dt_seconds","upper_z_colocated_um","source_z_lower_edge_um","output_x_lower_edge_um",
                  "source_eh_sha256","source_delay_sha256","pml"):
            if m[k]!=old[k]:raise ValueError("Axial perturbation changes registered optical input: "+k)
        with np.load(oldpath.with_suffix(".npz")) as a,np.load(f.with_suffix(".npz")) as b:
            for key in ("upper_x_edges_um","upper_y_edges_um","port_y_edges_um","port_z_edges_um","edges_y_um","edges_z_um"):
                np.testing.assert_array_equal(a[key],b[key])
        stage_meta[role]={"raw_sha256":m["raw_sha256"],"cells":int(np.prod(m["half_y_shape"])),
             "steps":m["executed_steps"],"dt_seconds":m["dt_seconds"],"simulated_fs":m["window_fs"][-1],
             "native_cuda_seconds":m["performance"]["cuda_event_elapsed_seconds"],
             "compile_seconds":m["performance"]["compile_seconds"],"duration_qualified":m["duration"]["qualified"],
             "global_peak_mib":json.loads((native/(stem+"-telemetry.json")).read_bytes())["telemetry"]["global_peak_mib"]}
    out=diagnostics(original,finer,registration["predicted_guide_phase_principal_rad"])
    out.update(protocol_sha256=sha(PROTOCOL),original_device_raw_sha256=nominal["raw_sha256"],
               wavelength_nm=registration["wavelength_nm"],stages=stage_meta,native_guide_power=finer["native_power"],
               vendor_guide_power=finer["vendor_guide_power"],vendor_signed_power_error_pp=finer["signed_power_error_pp"],
               matched_vendor_power_qualified=finer["matched_vendor_power_qualified"],
               caveat="Agreement with the diagnostic one-way phase prediction is independent of the commercial power gates and intermesh tolerances.")
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True);p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--preflight",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--analysis-only",action="store_true")
    a=p.parse_args();registration,nominal=registered_inputs(a.baseline,a.preflight)
    if not a.analysis_only:acquire(a.data.resolve(),STUDY)
    result=analyze(a.baseline,a.data,registration,nominal)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
