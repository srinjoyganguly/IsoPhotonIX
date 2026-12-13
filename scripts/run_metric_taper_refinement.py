"""Run and evaluate the axial-grid-only taper study against the original 20 nm grating."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.acquire_metric_study import acquire
from scripts.measure_finite_metric import sha
from scripts.measure_metric_delayed_return import complex_history, intervals
from scripts.metric_taper_refinement import PROTOCOL, STUDY, physical_grid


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
    return registration, nominal, check["native_host_constructions"]["refined"]["epsilon_sha256"]


def diagnostics(coarse,fine,predicted):
    def coeff(obj,name):
        return complex_history(obj["spectrum"][name])
    s11,old11=coeff(fine,"s11"),coeff(coarse,"s11")
    s21,old21=coeff(fine,"s21"),coeff(coarse,"s21")
    phase=np.angle(s21*old21.conj())
    residual=np.angle(np.exp(1j*(phase-np.asarray(predicted))))
    available=np.array(coarse["phase_anchor_qualified"]) & np.array(fine["phase_anchor_qualified"])
    settled=np.asarray(coarse["temporal_aperture_power_qualified"]) & fine["temporal_aperture_power_qualified"]
    eligible=available & settled & coarse["guide_time_phase_qualified"] & fine["guide_time_phase_qualified"]
    if eligible.size!=5:raise ValueError("The registered signed study requires exactly five wavelengths")
    count=int(np.count_nonzero(eligible & (abs(residual)<=.35)))
    rms=lambda v:float(np.sqrt(np.mean(v[eligible]**2))) if np.any(eligible) else None
    p0,p1=rms(phase),rms(residual)
    dp=100*(np.asarray(fine["native_power"])-coarse["native_power"])
    return {"phase_change_rad":phase.tolist(),"predicted_phase_rad":np.asarray(predicted).tolist(),
            "measured_minus_model_principal_rad":residual.tolist(),"phase_eligible":eligible.tolist(),
            "predicted_residual_within_0p35rad_count":count,
            "model_RMS_residual_rad":p1,"zero_prediction_RMS_residual_rad":p0,
            "axial_dispersion_attribution_qualified":bool(count>=4 and p0 is not None and p1<.5*p0),
            "native_guide_power_delta_pp":dp.tolist(),"native_complex_return_change_magnitude":abs(s11-old11).tolist(),
            "native_guide_power_spatial_gate":(settled&(abs(dp)<=1)).tolist(),
            "native_guide_phase_spatial_gate":(eligible&settled&(abs(phase)<=.1)).tolist()}


def weak_return(original, refined):
    """Use the same spatial masks and complex-amplitude limit as the original mesh study."""
    before, after = (complex_history(row["spectrum"]["s11"]) for row in (original, refined))
    amplitude = np.logical_and(original["temporal_aperture_power_qualified"],
                               refined["temporal_aperture_power_qualified"])
    eligible = amplitude & (np.minimum(abs(before), abs(after)) >= .02)
    for row in (original, refined):
        eligible &= row["phase_anchor_qualified"]
        eligible &= row["spectrum"]["weak_return_time"]["phase_qualified"]
    phase = np.angle(after * before.conj())
    return dict(amplitude_pass=(amplitude & (abs(after - before) <= .005)).tolist(),
                phase_available=eligible.tolist(),
                phase_delta_rad=[float(v) if ok else None for v, ok in zip(phase, eligible, strict=True)],
                phase_pass=(eligible & (abs(phase) <= .1)).tolist())


def arrivals(row, reference):
    """Keep actual interval bounds. Sub-window changes in group delay are unresolved."""
    times = np.asarray(row["native"]["device"]["window_fs"])
    mids = (times[:-1] + times[1:]) / 2
    guide = intervals(row["spectrum"]["guide_history"], times)
    reflected = intervals(row["spectrum"]["return_history"], times)
    with np.load(reference) as raw:
        ref_peak = float(raw["energy_time_fs"][np.argmax(raw["energy_history"][-1])])
    main = int(np.argmax(guide))
    late = np.flatnonzero(mids >= 1550)
    result = dict(reference_energy_peak_fs=ref_peak, guide_window_fs=times[main:main+2].tolist(),
                  late_return_window_fs=None, late_to_quiet_ratio=None)
    if late.size:
        peak = int(late[np.argmax(reflected[late])])
        quiet = reflected[(mids >= 1250) & (mids <= 1550)]
        result["late_return_window_fs"] = times[peak:peak+2].tolist()
        if quiet.size >= 2 and np.median(quiet) > 0:
            result["late_to_quiet_ratio"] = float(reflected[peak] / np.median(quiet))
    return result


def analyze(baseline, parent, registration, nominal, refined_epsilon):
    study=parent/STUDY;native=study/"native"
    case=baseline/"portable-execution/tidy3d-20/spectrum.json"
    original=json.loads(case.read_bytes());finer=json.loads((study/"spectrum.json").read_bytes())
    for key in ("wavelength_um", "commercial_reference_sha256", "vendor_guide_power",
                "receiver_sha256", "receiver_neff", "aperture_cases"):
        if original[key] != finer[key]:
            raise ValueError("The baseline and axial-only comparison differ in " + key)
    if original["native_power"] != registration["baseline_20nm_power"]:
        raise ValueError("Original guide power differs from its preregistered values")
    stage_meta={}
    for role in ("reference","device"):
        stem=f"tidy3d-mirror-y-20nm-{role}-run-gpu"
        f=native/(stem+".json");m=json.loads(f.read_bytes())
        if (m["protocol_sha256"]!=sha(PROTOCOL) or m["physical_study"]!=STUDY or m["requested_target"]!="gpu" or
            m["raw_sha256"]!=sha(f.with_suffix(".npz"))):
            raise ValueError("Study does not contain the requested original CUDA fields")
        if role == "device" and m["epsilon_sha256"] != refined_epsilon:
            raise ValueError("The evolved device differs from the preflight dielectric construction")
        oldpath=baseline/"full-exact"/(stem+".json");old=json.loads(oldpath.read_bytes())
        telemetry_path = native / (stem + "-telemetry.json")
        telemetry = json.loads(telemetry_path.read_bytes())
        perf = m["performance"]
        if (old != original["native"][role] or m != finer["native"][role]
                or old["raw_sha256"] != sha(oldpath.with_suffix(".npz"))
                or telemetry["native_report_sha256"] != sha(f)
                or not telemetry["all_native_steps_observed"]
                or m["half_y_shape"] != registration["candidate_mesh_shape"]
                or perf["platform"] != "gpu" or perf["device"] != m["actual_execution_device"]
                or perf["steps"] != m["executed_steps"] or perf["cuda_event_elapsed_seconds"] is None):
            raise ValueError("The optical acquisition and measured CUDA telemetry do not agree")
        for k in ("geometry","role","local_tooth_nm","domain","physical_domain_um","fdtdx_version","jax_version",
                  "dt_seconds","upper_z_colocated_um","source_z_lower_edge_um","output_x_lower_edge_um",
                  "source_eh_sha256","source_delay_sha256","pml"):
            if m[k]!=old[k]:raise ValueError("Axial perturbation changes registered optical input: "+k)
        with np.load(oldpath.with_suffix(".npz")) as a,np.load(f.with_suffix(".npz")) as b:
            np.testing.assert_array_equal(physical_grid(a["edges_x_um"]), b["edges_x_um"])
            for key in ("wavelength_um","energy_time_fs","upper_x_edges_um","upper_y_edges_um","port_y_edges_um","port_z_edges_um","edges_y_um","edges_z_um"):
                np.testing.assert_array_equal(a[key],b[key])
        stage_meta[role]={"raw_sha256":m["raw_sha256"],"cells":int(np.prod(m["half_y_shape"])),
             "steps":m["executed_steps"],"dt_seconds":m["dt_seconds"],"simulated_fs":m["window_fs"][-1],
             "native_cuda_seconds":m["performance"]["cuda_event_elapsed_seconds"],
             "compile_seconds":m["performance"]["compile_seconds"],"duration_qualified":m["duration"]["qualified"],
             "global_peak_mib":telemetry["telemetry"]["global_peak_mib"], "receipt_sha256":sha(f),
             "telemetry_sha256":sha(telemetry_path), "synchronized_seconds":perf["synchronized_step_seconds"],
             "acquisition_id":perf["acquisition_id"], "device":perf["device"], "gpu":m["device_kind"],
             "jax":m["jax_version"], "fdtdx":m["fdtdx_version"], "epsilon_sha256":m["epsilon_sha256"]}
        clock_path = study / (role + "-wall.json")
        if clock_path.exists():
            clock = json.loads(clock_path.read_bytes())
            if clock["receipt_sha256"] != sha(f) or clock["resumed_after_step"] != perf["resumed_after_step"]:
                raise ValueError("Wall timing belongs to another native acquisition")
            stage_meta[role].update(wall_seconds=clock["wall_seconds"],
                                    wall_since_step=clock["resumed_after_step"])
    out=diagnostics(original,finer,registration["predicted_guide_phase_principal_rad"])
    overall = study / "acquisition-wall.json"
    if overall.exists():
        clock = json.loads(overall.read_bytes())
        if clock["spectrum_sha256"] != sha(study / "spectrum.json"):
            raise ValueError("Acquisition timing belongs to another spectrum")
        out["wall_timing"] = clock
    ref = "tidy3d-mirror-y-20nm-reference-run-gpu.npz"
    out.update(protocol_sha256=sha(PROTOCOL),original_device_raw_sha256=nominal["raw_sha256"],
               source_eh_sha256=nominal["source_eh_sha256"], source_delay_sha256=nominal["source_delay_sha256"],
               receiver_sha256=finer["receiver_sha256"], commercial_reference_sha256=finer["commercial_reference_sha256"],
               s11=finer["spectrum"]["s11"], s21=finer["spectrum"]["s21"],
               weak_return=weak_return(original, finer),
               original_arrivals=arrivals(original, baseline / "full-exact" / ref),
               refined_arrivals=arrivals(finer, native / ref),
               temporal_aperture_power_qualified=finer["temporal_aperture_power_qualified"],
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
    a = p.parse_args()
    registration, nominal, refined_epsilon = registered_inputs(a.baseline, a.preflight)
    if a.analysis_only:
        from scripts.reduce_finite_metric_device import reduce
        folder = a.data / STUDY
        for raw, saved in ((a.baseline / "full-exact", a.baseline / "portable-execution/tidy3d-20/spectrum.json"),
                           (folder / "native", folder / "spectrum.json")):
            stored = json.loads(saved.read_bytes())
            stored.pop("mesh_comparison", None)
            if reduce(raw, 20) != stored:
                raise ValueError("Stored spectrum differs from its independently reduced full E/H fields")
    else:
        acquire(a.data.resolve(),STUDY)
    result = analyze(a.baseline, a.data, registration, nominal, refined_epsilon)
    a.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
