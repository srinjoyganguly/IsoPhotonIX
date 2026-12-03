"""Verify all signed sheet diagnostics, physical device identity, portable runs and optional GUI output."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(measured,expected):
    return float(np.linalg.norm(measured-expected)/np.linalg.norm(expected))


def forensic(data,mode_ref,platform):
    root=data/(platform+"-points");control=data/(platform+"-empty")
    met=read(root/"metadata.json");base=read(control/"metadata.json")
    checks={}
    with np.load(root/"arrays.npz") as observed,np.load(control/"arrays.npz") as bare,np.load(mode_ref/"arrays.npz") as prior:
        neutral={k:bool(np.array_equal(observed[k],bare[k])) for k in bare.files}
        checks["observers_preserved_original_fields_bitwise"]=all(neutral.values())
        sign_error=rel(observed["modal_amplitudes"],-.5*prior["modal_amplitudes"])
        checks["negative_half_amplitude_modal_scaling"]=sign_error<=1e-5
        probe=observed["probe_native_dft"];e=probe[:,:3];h=probe[:,3:].conj()
        flow=.5*np.stack([e[:,1]*h[:,2]-e[:,2]*h[:,1], e[:,2]*h[:,0]-e[:,0]*h[:,2],
                          e[:,0]*h[:,1]-e[:,1]*h[:,0]],axis=1)
        flow_error=rel(observed["probe_spectral_poynting"],flow)
        checks["complex_poynting_vector_from_signed_native_fields"]=bool(flow_error<=1e-8 and flow[0,0].real<0)
        resolved_phase=max(p["dft_max_resolved_phase_residual_rad"] for p in met["point_probes"])
        checks["point_probes_independent_signed_dft"]=all(p["dft_check_qualified"] for p in met["point_probes"])
        checks["explicit_requested_native_device"]=all(m["requested_device"]==platform and m["performance"]["platform"]==platform for m in (met,base))
        export=data/("export-"+platform)
        repeat=read(export/"replay-checks.json")
        notebook_runs=list((export/"output").glob("*/metadata.json"))
        if len(notebook_runs)!=1:
            raise ValueError("Expected one native notebook execution.")
        timings={"with_observers":met["performance"],"without_observers":base["performance"],
                 "exported_python":read(export/"executed-python/metadata.json")["performance"],
                 "exported_notebook":read(notebook_runs[0])["performance"]}
        checks["four_distinct_native_executions"]=len({row["acquisition_id"] for row in timings.values()})==4
        checks["same_native_backend_and_positive_step_clock"]=all(row["platform"]==platform and
            row["synchronized_step_seconds"]>0 and (platform=="cpu" or row["cuda_event_elapsed_seconds"]>0)
            for row in timings.values())
        checks["python_and_jupyter_replays"]=all(r["passed"] and r["physical_clock_preserved"] for r in repeat.values())
        result=dict(checks=checks,actual_device=met["actual_device"],device_name=met["device_name"],qualified=bool(all(checks.values())),
            numerical_version=met["versions"],signed_source=met["source"],native_coordinates_um=observed["monitor_x_um"].tolist(),
            point_coordinates_um=observed["probe_xyz_um"].tolist(),untouched_observer_free_arrays=neutral,
            signed_half_drive_modal_complex_error=sign_error,independent_poynting_relative_l2=flow_error,
            local_signed_x_flow=flow[:,0].real.tolist(),source_frequency_max_phase_residual_rad=resolved_phase,
            numerical_archive_sha256=sha(root/"arrays.npz"),observer_free_archive_sha256=sha(control/"arrays.npz"),
            measured_stage_timings=timings,
            portable=repeat)
    return result


def review(data,modal_data,with_gpu):
    platforms=("cpu","gpu") if with_gpu else ("cpu",)
    rows={d:forensic(data,modal_data/"r14-rev-100",d) for d in platforms}
    record=dict(procedure="scripts/review_combined_sheet_study.py",platforms=rows,
        classification="Actual fields and fundamental source-frequency projections; calibrated S parameters require a separate incident/reference run.",
        qualified=all(row["qualified"] for row in rows.values()))
    if with_gpu:
        with np.load(data/"cpu-points"/"arrays.npz") as c,np.load(data/"gpu-points"/"arrays.npz") as g:
            keys=("fields","raw_fields","probe_synchronized_fields","probe_native_dft","probe_spectral_poynting",
                  "monitor_phasors","modal_amplitudes","receiver_mode_e","receiver_mode_h")
            errors={k:rel(g[k],c[k]) for k in keys}
            for key in ("probe_synchronized_time_fs","probe_xyz_um","monitor_x_um","monitor_plane_y_um","monitor_plane_z_um","epsilon"):
                if not np.array_equal(c[key],g[key]):
                    raise ValueError("Native GPU and CPU receivers must have identical coordinates, material and clock.")
        record.update(cpu_gpu_relative_l2=errors,cpu_gpu_gate=max(errors.values())<=1e-4)
        record["qualified"] &= record["cpu_gpu_gate"]
    return record


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("modal_data",type=Path)
    p.add_argument("output",type=Path);p.add_argument("--gpu",action="store_true");a=p.parse_args()
    result=review(a.data,a.modal_data,a.gpu)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    if not result["qualified"]:raise SystemExit("The complete measured receiver study did not qualify.")
