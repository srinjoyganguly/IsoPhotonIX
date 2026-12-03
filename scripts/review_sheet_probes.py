"""Check sheet-study spatial coordinates, observer neutrality, signed DFT and portable replays."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_e_at_coordinate(raw, point, dx):
    """Independent tensor-product interpolation directly on each original staggered E lattice."""
    fields = raw.transpose(0, 3, 2, 1)
    cell = np.asarray(point) / dx + np.asarray(fields.shape[1:]) / 2
    result = []
    for axis in range(3):
        # Native FDTDX first averages to Ez, then physical detector coordinates interpolate.
        # Reproduce the physical ordering from *raw* entries, retaining both stages at sub-cell points.
        ez_lo = np.floor(cell - np.array([0, 0, .5])).astype(int)
        ez_frac = cell - np.array([0, 0, .5]) - ez_lo
        total = 0.
        for a in np.ndindex(2, 2, 2):
            center = ez_lo + a + np.array([0, 0, .5])
            y = center - np.eye(3)[axis] * .5
            base = np.floor(y).astype(int)
            fractions = y - base
            center_weight = np.prod(np.where(a, ez_frac, 1 - ez_frac))
            for b in np.ndindex(2, 2, 2):
                local_weight = np.prod(np.where(b, fractions, 1 - fractions))
                total += center_weight * local_weight * fields[(axis, *tuple(base + b))]
        result.append(total)
    return np.asarray(result)


def replay(path):
    r = read_json(path)
    return dict(passed=r["passed"], arrays=len(r["arrays"]["arrays.npz"]),
                exact=r["all_arrays_exact"], actual_device=r["actual_device"], check_sha256=sha(path))


def audit(data, route):
    cfg = read_json(data/(route+"-points")/"config.json")
    d = data/(route+"-points")
    control = data/(route+"-empty")/"out"
    physical = d/"out"
    m = read_json(physical/"metadata.json")
    with np.load(control/"arrays.npz", allow_pickle=False) as ref, np.load(physical/"arrays.npz", allow_pickle=False) as measured:
        exact = {k: bool(np.array_equal(ref[k], measured[k])) for k in ref.files}
        fields = measured["probe_synchronized_fields"]
        times = measured["probe_synchronized_time_fs"]
        native = measured["probe_native_dft"]
        offline = measured["probe_offline_dft"]
        xyz = measured["probe_xyz_um"]
        power = np.linalg.norm(native, axis=1)
        residual = np.linalg.norm(native - offline, axis=1) / power
        echeck = []
        if m["solver"] == "fdtdx":
            for i,p in enumerate(xyz):
                independent = raw_e_at_coordinate(measured["raw_fields"], p, m["grid_spacing_um"])
                echeck.append(float(np.linalg.norm(independent - fields[-1,i,:3]) /
                                    np.linalg.norm(fields[-1,i,:3])))
        clock_ok = bool(len(times)==len(fields) and np.all(np.diff(times)>0))
        qualified = (all(exact.values()) and clock_ok and len(xyz)==2 and fields.shape[1:]==(2,6)
                     and max(residual)<=.01 and all(v<=2e-6 for v in echeck)
                     and all(p["dft_check_qualified"] for p in m["point_probes"]))
        record = dict(solver=m["solver"],requested_device=m["requested_device"],actual_device=m["actual_device"],
                    device_name=m["device_name"],solver_versions=m["versions"],grid_shape=m["grid_shape"],
                    steps=m["time_steps"],recorded_time_steps=len(times),time_step_fs=m["time_step_fs"],
                    coordinates_um=xyz.tolist(),original_arrays_unperturbed=exact,
                    signed_trace_shape=list(fields.shape),dft_relative_residuals=residual.tolist(),
                    max_resolved_phase_rad=[p["dft_max_resolved_phase_residual_rad"] for p in m["point_probes"]],
                    final_raw_yee_electric_field_relative_residual=echeck,point_field_peaks=np.max(abs(fields),axis=0).tolist(),
                    step_clock_increasing=clock_ok,qualified=bool(qualified),performance=m.get("performance"),
                    config_sha256=sha(d/"config.json"),observed_archive_sha256=sha(physical/"arrays.npz"),
                    observer_free_sha256=sha(control/"arrays.npz"))
    notebooks = list((d/"replay"/"output").glob("*/reproduction-check.json"))
    if notebooks:
        if len(notebooks)!=1:
            raise ValueError("Expected a unique measured notebook replay receipt.")
        record["python"] = replay(d/"python-replay"/"reproduction-check.json")
        record["notebook"] = replay(notebooks[0])
        record["qualified"] &= record["python"]["passed"] and record["notebook"]["passed"]
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--gpu",action="store_true")
    a=p.parse_args()
    rows={route:audit(a.data,route) for route in (["meep","fdtdx","cuda"] if a.gpu else ["meep","fdtdx"])}
    record=dict(procedure="scripts/review_sheet_probes.py",native_runs=rows,
        observables="Two fractional-cell spatial probes, signed H/E traces with per-solver clocks, an independent offline frequency transform of the history and native frequency-domain measurements. FDTDX also checks the final electric sample against direct interpolation of the untouched raw Yee field.",
        qualification="Original field and geometry arrays must be bit-exact after adding observers. Positive-frequency complex relative residual <=0.01, resolved component phase difference <=0.05 rad and final FDTDX raw volume sample <=2e-6 relative.",
        commercial_comparison="The Meep current sheet and FDTDX directed E/H plane have different drives. The control tests the accuracy and noninterference of each physical receiver.",
        qualified=all(v["qualified"] for v in rows.values()))
    if a.gpu:
        with np.load(a.data/"fdtdx-points/out/arrays.npz") as cpu,np.load(a.data/"cuda-points/out/arrays.npz") as gpu:
            dual={key:float(np.linalg.norm(cpu[key]-gpu[key])/np.linalg.norm(cpu[key]))
                  for key in ("fields","raw_fields","probe_synchronized_fields","probe_native_dft")}
        record["fdtdx_cpu_gpu_relative_l2"]=dual
        record["fdtdx_cpu_gpu_gate_1e_4"]=max(dual.values())<=1e-4
        record["qualified"] &= record["fdtdx_cpu_gpu_gate_1e_4"]
    a.output.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    if not record["qualified"]:
        raise SystemExit("One or more sheet receiver checks failed; inspect the saved evidence.")


if __name__=="__main__":
    main()
