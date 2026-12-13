"""Re-reduce the three matched field pairs and report independent time, etch and receiver tests."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.check_metric_etch import AXIAL, AXIAL_RECEIPT, FIXED, MATCH, axial_inputs, read, validate_axes
from scripts.measure_finite_metric import sha
from scripts.measure_metric_delayed_return import complex_history
from scripts.metric_etch_receiver import common, incident_difference, plane
from scripts.metric_etch_refinement import CONTROL, DT, END_FS, PROTOCOL, REFINED, STUDIES
from scripts.reduce_finite_metric_device import reduce
from scripts.run_metric_etch import verify_native, verify_plan
from scripts.run_metric_taper_refinement import arrivals, weak_return


def verify_pair(data):
    stages = [row["native"][role] for row in data for role in ("reference","device")]
    if len(stages) != 4:
        raise ValueError("Expected four GPU stages")
    keys = ("source_delay_sha256", "source_eh_sha256", "worker_sha256", "study_implementation_sha256",
            "study_dispatch_sha256", "evolution_implementation_sha256", "restart_implementation_sha256",
            "duration_implementation_sha256", "grid_implementation_sha256", "observation_implementation_sha256")
    for key in keys:
        digests = {stage[key] for stage in stages}
        if len(digests) != 1 or len(bytes.fromhex(stages[0][key])) != 32:
            raise ValueError("Mismatched GPU "+key)


def verify_schedule(stage, role, *, horizons=END_FS):
    perf = stage["performance"]
    expected = [math.ceil(t*1e-15/DT) for t in range(360, horizons[role]+1, 120)]
    windows = perf["measured_windows"]
    if ([r["end"] for r in windows] != expected or stage["native_index_windows"] != expected
            or stage["window_fs"] != [n*DT*1e15 for n in expected]):
        raise ValueError("Unregistered physical windows")
    def check(record, steps):
        if (record["steps"] != steps or record["dt_seconds"] != DT
                or record["cells"] != math.prod(stage["half_y_shape"]) or record["grid_shape"] != stage["half_y_shape"]
                or record["platform"] != "gpu" or record["device"] != stage["actual_execution_device"]
                or not math.isclose(record["simulated_time_fs"], steps*DT*1e15, rel_tol=1e-13)):
            raise ValueError("Window duration, GPU or grid differs from the registered stage")
    check(perf, expected[-1])
    for row in windows:
        check(row["performance"], row["end"]-row["start"])


def clock(location, role, stage, *, horizons=END_FS, protocol=PROTOCOL):
    verify_schedule(stage, role, horizons=horizons)
    stem = f"tidy3d-mirror-y-20nm-{role}-run-gpu"
    path = location / "native" / (stem+".json")
    telemetry = path.with_name(stem+"-telemetry.json")
    report = read(telemetry)
    wall = read(location / (role+"-wall.json"))
    perf = stage["performance"]
    windows = perf["measured_windows"]
    last = 0
    for row in windows:
        if row["start"] != last or row["end"] <= last:
            raise ValueError("Unmeasured interval in CUDA schedule")
        last = row["end"]
    for key in ("compile_seconds","synchronized_step_seconds","step_batches","cuda_event_elapsed_seconds"):
        if not math.isclose(sum(r["performance"][key] for r in windows), perf[key], rel_tol=1e-12):
            raise ValueError("Inconsistent GPU aggregate for "+key)
    measured = perf["cuda_event_elapsed_seconds"]
    if (last != perf["steps"] or last != stage["executed_steps"]
            or report["native_report_sha256"] != sha(path) or not report["all_native_steps_observed"]
            or wall["receipt_sha256"] != sha(path) or wall["resumed_after_step"] != perf["resumed_after_step"]):
        raise ValueError("Timing and native receipt disagree")
    admission = location / "memory" / ("tidy3d-20nm-"+role+"-admission.json")
    plan = read(admission)
    for item in plan["evidence"].values():
        if sha(admission.parent/item["file"]) != item["sha256"]:
            raise ValueError("Changed admission evidence")
    profile = plan["profile"]
    gpu = report["telemetry"]
    if (plan["protocol_sha256"] != sha(protocol) or not plan["fits_at_profile"]
            or profile["role"] != role or profile["native_cells"] != perf["cells"]
            or profile["device_kind"] != stage["device_kind"]
            or profile["required_free_mib"] > plan["at_profile"]["free_mib"]):
        raise ValueError("Hardware profile and device acquisition disagree")
    return dict(receipt_sha256=sha(path), raw_sha256=stage["raw_sha256"], admission_sha256=sha(admission),
                telemetry_sha256=sha(telemetry), acquisition_id=perf["acquisition_id"], gpu=stage["device_kind"],
                device=perf["device"], cells=perf["cells"], steps=last, dt_seconds=stage["dt_seconds"],
                simulated_fs=stage["window_fs"][-1], duration_qualified=stage["duration"]["qualified"],
                compile_seconds=perf["compile_seconds"], synchronized_seconds=perf["synchronized_step_seconds"],
                cuda_event_seconds=measured, wall_seconds=wall["wall_seconds"], wall_since_step=wall["resumed_after_step"],
                required_free_mib=profile["required_free_mib"], profile_free_mib=plan["at_profile"]["free_mib"],
                board_peak_mib=gpu["global_peak_mib"], board_samples=gpu["samples"])


def stages(location, case, preflight, old, row, root):
    folder = location / case
    result = {}
    for role, meta in row["native"].items():
        verify_native(case,preflight[case],role,meta)
        if any(meta[key] != old["native"][role][key] for key in FIXED):
            raise ValueError("Altered optical input")
        name = f"tidy3d-mirror-y-20nm-{role}-run-gpu.npz"
        with np.load(root/AXIAL/"native"/name) as source, np.load(folder/"native"/name) as obj:
            validate_axes(source, obj, case)
        result[role] = clock(folder, role, meta)
    timing_path = folder / "acquisition-wall.json"
    if timing_path.exists():
        duration = read(timing_path)
        if duration["spectrum_sha256"] != sha(folder / "spectrum.json"):
            raise ValueError("Wall time belongs to another spectrum")
        result["total"] = duration
    return result


def compare(a,b):
    def value(name):
        return (complex_history(row["spectrum"][name]) for row in (a,b))
    x,y = value("s21")
    r,s = value("s11")
    change = 100*(abs(y)**2-abs(x)**2)
    delta = np.angle(y*x.conj())
    settled = np.logical_and(a["temporal_aperture_power_qualified"], b["temporal_aperture_power_qualified"])
    valid = settled & a["guide_time_phase_qualified"] & b["guide_time_phase_qualified"]
    reflection = weak_return(a,b)
    eligible = settled.copy()
    for row in (a,b):
        eligible &= row["phase_anchor_qualified"]
        eligible &= row["spectrum"]["weak_return_time"]["amplitude_qualified"]
    reflection["amplitude_available"] = eligible.tolist()
    reflection["amplitude_pass"] = (eligible & reflection["amplitude_pass"]).tolist()
    reflection["phase_available"] = (eligible & reflection["phase_available"]).tolist()
    reflection["phase_pass"] = (eligible & reflection["phase_pass"]).tolist()
    reflection["phase_delta_rad"] = [v if ok else None for v,ok in
                                     zip(reflection["phase_delta_rad"],reflection["phase_available"],strict=True)]
    return dict(power_delta_pp=change.tolist(), guide_phase_delta_rad=delta.tolist(),
                power_pass=(settled & (abs(change)<=1)).tolist(),
                phase_available=valid.tolist(), phase_pass=(valid & (abs(delta)<=.1)).tolist(),
                complex_return_delta_magnitude=abs(s-r).tolist(), weak_return=reflection)


def native(folder, row):
    md = row["native"]["device"]
    return dict(courant_factor=md["courant_factor"], half_y_shape=md["half_y_shape"],
                epsilon_sha256=md["epsilon_sha256"], receiver_sha256=row["receiver_sha256"],
                power=row["native_power"], s21=row["spectrum"]["s21"], s11=row["spectrum"]["s11"],
                time_aperture_pass=row["temporal_aperture_power_qualified"],
                vendor_error_pp=row["signed_power_error_pp"], vendor_pass=row["matched_vendor_power_qualified"],
                arrivals=arrivals(row,folder/"native/tidy3d-mirror-y-20nm-reference-run-gpu.npz"))


def taper_estimate(grid):
    """Independent one-way propagation estimate only. No scattering or phase correction."""
    from scripts.measure_metric_taper_dispersion import model_phase, settings
    model = settings("tidy3d", 12)
    values = []
    for folder in grid:
        with np.load(folder/"native/tidy3d-mirror-y-20nm-device-run-gpu.npz") as device:
            x,z = device["edges_x_um"],device["edges_z_um"]
        dt = read(folder/"spectrum.json")["native"]["device"]["dt_seconds"]*1e15
        values.append([model_phase(x,z,dt,model,wave)["phase_rad"] for wave in read(PROTOCOL)["wavelength_nm"]])
    time, etch = np.diff(values,axis=0)
    return dict(time_only_rad=time.tolist(), etch_only_rad=etch.tolist(),
                model_sha256=sha(Path(__file__).with_name("measure_metric_taper_dispersion.py")))


def projection_masks(native, control, refined):
    """Require agreement on the native grids and both common bases, by wavelength."""
    def intersect(key):
        masks = np.asarray([row[key] for row in (native, control, refined)])
        if masks.shape != (3, 5) or masks.dtype != bool:
            raise ValueError("Expected three five-wavelength Boolean masks")
        return masks.all(axis=0)
    power, phase = intersect("power_pass"), intersect("phase_pass")
    return dict(power_pass=power.tolist(), phase_pass=phase.tolist(), joint_pass=(power & phase).tolist())


def analyze(root, folder):
    check = folder/"preflight.json"
    preflight = verify_plan(root,check,replay=True)
    old = axial_inputs(root)
    paths = [root/AXIAL, folder/CONTROL, folder/REFINED]
    data = [old]
    for path in paths:
        row = read(path/"spectrum.json")
        if reduce(path/"native", 20) != row:
            raise ValueError("Native E/H reduction changed for "+path.name)
        if path != paths[0]:
            data.append(row)
    _, a, b = data
    verify_pair((a,b))
    for key in ("wavelength_um","commercial_reference_sha256","vendor_guide_power","receiver_neff","aperture_cases"):
        if old[key] != a[key] or a[key] != b[key]:
            raise ValueError("Altered spectrum, material, crop or receiver")
    if old["receiver_sha256"] != a["receiver_sha256"]:
        raise ValueError("Step-only case changed the receiver")
    for role in ("reference","device"):
        ma,mb = a["native"][role],b["native"][role]
        if any(ma[k] != mb[k] for k in MATCH + ("native_index_windows", "window_fs", "actual_execution_device")):
            raise ValueError("Changed source, timing, plane or hardware in the vertical control")
        name = f"tidy3d-mirror-y-20nm-{role}-run-gpu.npz"
        with np.load(paths[1]/"native"/name) as u, np.load(paths[2]/"native"/name) as v:
            np.testing.assert_array_equal(u["energy_time_fs"],v["energy_time_fs"])
    md = a["native"]["device"]
    ref,control,refined = [plane(p,row) for p,row in zip(paths,data,strict=True)]
    timings = {case:stages(folder,case,preflight,old,row,root) for case,row in zip(STUDIES,(a,b),strict=True)}
    native_change = compare(a,b)
    coarse_view = common(control,refined,(a,b),True)
    fine_view = common(control,refined,(a,b),False)
    return dict(schema="isophotonix.etch-z.v1",protocol_sha256=sha(PROTOCOL),preflight_sha256=sha(check),
                axial_receipt_sha256=sha(AXIAL_RECEIPT),worker_sha256=md["worker_sha256"],
                source_eh_sha256=md["source_eh_sha256"],matched_delay_sha256=md["source_delay_sha256"],
                fdtdx=md["fdtdx_version"],jax=md["jax_version"],wavelength_nm=read(PROTOCOL)["wavelength_nm"],
                vendor_power=old["vendor_guide_power"],commercial_reference_sha256=old["commercial_reference_sha256"],
                arrivals_old=arrivals(old,paths[0]/"native/tidy3d-mirror-y-20nm-reference-run-gpu.npz"),
                control=native(paths[1],a),refined=native(paths[2],b),
                time_only=dict(**compare(old,a),incident=incident_difference(ref,control)),
                etch_only=dict(**native_change,incident=incident_difference(control,refined)),
                unetched_taper_diagnostic=taper_estimate(paths),
                control_basis=coarse_view, refined_basis=fine_view,
                projection_robust=projection_masks(native_change,coarse_view,fine_view), timing=timings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = analyze(args.baseline,args.folder)
    args.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False)+"\n")
