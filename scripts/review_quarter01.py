"""Verify the quarter-cell displacement and the signed two-mesh comparison."""
import argparse
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from scripts import check_ring_grid_z as independent, prepare_quarter01 as spec, review_ring_grid_z as old
from scripts.review_ring_grid_z import (ROLES, digest, inspect_log, key, performance, read, record,
                                        require, restart, threshold)

# The earlier audit is hash-pinned by a separate transport experiment.
# The regression test compares these functions with only the certificate key changed.
def audit(data,home,r,failed=False):
    for name,body in spec.sources(data,r).items():
        require((home/"frozen"/name).read_bytes()==body,"Different generated solver")
    cert=record(home/"certificate.json")
    solver=digest(home/"frozen/vertical-manifest.json")
    require(cert["mesh"]==r and cert["protocol_sha256"]==digest(spec.PLAN) and
            cert["frozen_sources_sha256"]==solver,"Uncertified translated material")
    expected=record(home/"frozen/parent-grid.json")
    memory=record(home/"fresh-memory.json")
    budget=digest(home/"fresh-memory.json")
    required=threshold(memory)
    ids=set()
    for role in ("reference","device"):
        profile=memory["roles"][role]
        flags=profile["memory_identity"]["allocator_flags"]
        require(flags["XLA_PYTHON_CLIENT_PREALLOCATE"]=="false" and
                flags["XLA_CLIENT_MEM_FRACTION"]==(None if failed else "0.375") and
                memory["admitted_at_measurement"] and memory["candidate_mesh"]==r and
                memory["baseline_mesh"]==r-4 and profile["performance"]["platform"]=="gpu"
                and profile["performance"]["cuda_event_elapsed_seconds"]>0,"Wrong memory trial")
        ids.add(profile["performance"]["acquisition_id"])
    checks={}
    for role in ROLES:
        label=key(r,role)
        m,path=read(home,label)
        g=expected[role]
        n=m["native"]
        a=m["fresh_memory_admission"]
        p=n["performance"]
        ids.add(p["acquisition_id"])
        c=cert["cases"][role]["0.25"]
        count=({28:156753,24:134360} if role==ROLES[-1] else {28:7344,24:6296})[r]
        require(not m["identity_errors"] and m["certificate_sha256"]==digest(home/"certificate.json")
                and m["frozen_sources_sha256"]==solver and m["config"]["geometry"]==g
                and c["material_sha256"]==n["material_sha256"] and c["plane_x_um"]==m["native_port_planes_x_um"]
                and n["source_switch_end_um_c"]==g["pulse_end_um_c"] and n["ring_x_shift_cells"]==g["ring_x_shift_cells"],
                "Wrong source, wall or clock")
        require(a["budget_sha256"]==budget and a["available_at_launch_mib"]>=a["required_with_reserve_mib"]>0
                and math.isclose(required,a["required_with_reserve_mib"],rel_tol=1.e-12)
                and memory["candidate_cells"]==p["cells"]
                and p["device"]==a["selected_device"]=="cuda:0" and p["platform"]=="gpu"
                and p["device_kind"]==a["device_kind"] and "NVIDIA" in p["device_kind"]
                and p["steps"]==n["time_steps"]==count==c["time_steps"] and p["grid_shape"]==g["shape"]
                and p["cells"]==math.prod(g["shape"]) and p["spacing_um"]==1/r
                and min(p["synchronized_step_seconds"],p["cuda_event_elapsed_seconds"])>0
                and math.isclose(n["time_step_um_c"],c["native_dt_um_over_c"],abs_tol=1e-9),
                "Unmatched native GPU stage")
        checks[role]=dict(stage=digest(home/(label+".json")),material=n["material_sha256"],
                          planes=m["native_port_planes_x_um"])
        with np.load(path,allow_pickle=False) as raw:
            t=raw["time_um_c"]
            np.testing.assert_allclose(t,np.arange(1,len(t)+1)*(count//len(t))*n["time_step_um_c"],
                                       rtol=1.e-12,atol=1.e-12)
            require(sha256(raw["permittivity_cross_section"].tobytes()).hexdigest()==c["port_eps_sha256"]
                    and all(np.isfinite(raw[k]).all() for k in ("ring_Hz","projections","time_um_c")),
                    "Invalid native observations")
            if role==ROLES[0]:
                lower=m
            if role==ROLES[-1]:
                require(m["source_reference_id"]==lower["native"]["performance"]["acquisition_id"]
                        and m["basis_sha256"]==lower["basis_sha256"]
                        and m["source_and_offsets_sha256"]==lower["source_and_offsets_sha256"]
                        and n["reciprocal_operator"]["new_links_sha256"]==c["new_links_sha256"],
                        "Different signed excitation or constitutive operator")
                resume=restart(home,m,raw)
    require(len(ids)==5 and all(ids),"Repeated acquisition identity")
    return dict(solver=solver,certificate=digest(home/"certificate.json"),budget=budget,checks=checks,
                restart=resume,logs=inspect_log(home,r,failed),timing=performance(home),admissible=not failed)


def independent_control(folder,r,report,controls):
    peaks,index = independent.replay(folder,r)
    np.testing.assert_array_equal(peaks,[p["wavelength_um"] for p in report["peaks"]])
    np.testing.assert_allclose(index,[v["beta"][:,independent.MODE]/independent.K[independent.MODE]
                                      for v in controls],atol=1e-10,rtol=0)
    return dict(peak_um=peaks.tolist(),index=index.tolist(),complex_entries=3*len(independent.W)*4)


def mesh(data,r):
    old.spec.check_forecast()
    original = record(old.spec.FORECAST)["meshes"][str(r)]
    require(digest(old.PARENTS[r])==original["parent_receipt_sha256"],"Changed spectrum")
    forecast = record(spec.TARGET)["meshes"][str(r)]
    folder = data/"ring-quarter01"/str(r)
    parent = old.checked_parent(data,r)
    public = data/"loaded-ring-x-registration-preflight"
    evidence = audit(data,folder,r)
    for log in evidence["logs"].values():
        if "code" in log:
            require(log["code"]==0 and log["samples"]>0,"Missing board measurements")
    ports = spec.verify_ports(data,r)
    half,a,before = old.solve(parent,r,public)
    quarter,b,after = old.solve(folder,r,public)
    require([p["wavelength_um"] for p in before["peaks"]]==original["peaks_um"],"Parent peaks")
    for case,path,controls in ((before,parent,a),(after,folder,b)):
        case["independent"] = independent_control(path,r,case,controls)
    comparison = old.compare(half,quarter)
    tests = old.straight_checks(a,b,forecast)
    models = old.bounds(comparison["central_shift_nm"],forecast["motion_nm"])
    require(models.pop("no_motion")==models["stationary"],"Stationary control")
    return dict(audit=evidence,ports=ports,straight=tests,half=before,quarter=after,
                quarter_minus_half=comparison,predictions=models),dict(half=half,quarter=quarter)


def strict(target):
    return all(target[k] for k in ("central_pass","powers_complete","all_powers_pass","phase_pass_each_channel"))


def review(data):
    cases,results = {},{}
    centres = {old.EXACT_ANSYS}
    for r in (24,28):
        row,cases[r] = mesh(data,r)
        results[r] = row
        centres.update(row[k]["peaks"][1]["wavelength_um"] for k in cases[r])
    ids = [stage["acquisition_id"] for row in results.values() for stage in row["audit"]["timing"].values()]
    require(len(ids)==len(set(ids))==10,"Acquisition identity reused")
    for r,pair in cases.items():
        for placement,s in pair.items():
            results[r][placement]["selected"] = [old.sample(s,w) for w in sorted(centres)]
    cross = {k:old.compare(cases[24][k],cases[28][k]) for k in cases[24]}
    drift = old.decomposition(*(cross[k]["central_shift_nm"] for k in ("half","quarter")))
    drift["quarter_nm"] = drift.pop("zero_nm")
    controls = all(v["passed"] for row in results.values() for v in row["straight"].values())
    temporal = all(row["quarter_minus_half"]["central_qualified"] for row in results.values())
    return dict(protocol=digest(spec.PLAN),forecast=digest(spec.TARGET),retry=digest(old.RETRY),
                reducers=[digest(k) for k in (__file__,old.__file__,independent.__file__)],
                channels=old.CHANNELS,bins=len(old.WAVES),prefixes=old.FRACTIONS,
                shared_um=[-3.85,3.85,-3.85,3.85],vendor_planes_um=[-4.2,4.2,-4.2,4.2],
                meshes=results,r28_minus_r24=cross,drift=drift,straight_pass=controls,
                central_time_pass=temporal,quarter_strict_pass=temporal and controls and strict(cross["quarter"]))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--mesh",type=int,choices=[24,28])
    args = p.parse_args()
    data = args.data.resolve()
    result = review(data) if not args.mesh else mesh(data,args.mesh)[0]
    raw = json.dumps(result,allow_nan=False,separators=(",",":")).encode()
    with args.output.open("xb") as f:
        f.write(gzip.compress(raw,compresslevel=9,mtime=0))
    print(result.get("drift",result.get("predictions")),result.get("quarter_strict_pass"))
