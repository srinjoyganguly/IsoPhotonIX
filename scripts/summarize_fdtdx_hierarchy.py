"""Compare independently acquired native hierarchy matrices at matched physical faces and frequencies."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pairs(values):
    values=np.asarray(values)
    return np.stack([values.real,values.imag],axis=-1).tolist()


def decode(values):
    a=np.asarray(values)
    return a[...,0]+1j*a[...,1]


def read(path):
    return json.loads(path.read_bytes())


def compare(root,native,fixture,prior):
    g=root/"gpu-r16";gp=read(g/"run.json");report=read(g/"report.json")
    mask=read(root/"mask.json");modes=read(root/"cpu-modes.json");cpu=read(root/"cpu-through.json")
    original=read(fixture/"direct-em.json");ref=original["reference"];model=original["study"]["model"]
    physical=gp["model"].copy();provenance=physical.pop("physical_provenance")
    if gp["device"]!="gpu" or "NVIDIA" not in gp["device_name"] or gp["material_model"]!="polygon-area":
        raise ValueError("The measured GPU target or material sampling differs from the registered experiment.")
    if physical!=model or gp["resolution"]!=16 or gp["after_source_cap_um_over_c"]!=300:
        raise ValueError("The native GPU model is not the physical GDS fixture.")
    if not (digest(fixture/"design.gds")==mask["mask_sha256"]==ref["mask_sha256"]==provenance["mask_sha256"]):
        raise ValueError("The aliases do not refer to the same measured physical mask.")
    if gp["numerical_sha256"]!=report["numerical_sha256"] or provenance["cpu_through_sha256"]!=digest(root/"cpu-through.json") or not cpu["passed"]:
        raise ValueError("Source identity or independent CPU calibration changed.")
    if provenance["native_basis_sha256"]!=digest(root/"cpu-modes.json") or provenance["geometry_audit_sha256"]!=digest(root/"mask.json"):
        raise ValueError("The independent native CPU geometry or mode evidence changed.")
    if digest(native/"arrays.npz")!=ref["array_sha256"] or digest(native/"config.json")!=ref["native_config_sha256"]:
        raise ValueError("The saved Meep physics or matrix differs from the shipped reference.")
    nreport=read(native/"report.json")
    projections=ref["serial_projection"]
    for name,expected in projections["native_archive_sha256"].items():
        if digest(native/(name+"-monitors.npz"))!=expected:
            raise ValueError("A signed Meep native field monitor changed.")
    names=[p["name"] for p in model["ports"]]
    if not names==ref["ports"]==report["port_order"]==modes["port_order"]:
        raise ValueError("Port order differs between sampled devices.")
    wavelengths=np.asarray(ref["wavelength_um"])
    if not np.array_equal(wavelengths,np.asarray(report["wavelength_um"])):
        raise ValueError("The two acquired frequency grids differ.")
    measured=decode(report["s"]);expected=decode(projections["s"]);previous=decode(ref["s"])
    with np.load(g/"arrays.npz",allow_pickle=False) as data:
        if not np.array_equal(data["s"],measured):
            raise ValueError("The GPU report differs from the original complex arrays.")
        valid=np.asarray(data["valid_column"],dtype=bool);reference_power=abs(data["reference_through"])**2
    if measured.shape!=expected.shape or measured.shape!=(3,4,4):
        raise ValueError("A complete three-frequency four-port hierarchy is required.")
    stages=[];settled={}
    min_after=float(original["study"]["minimum_ringdown"])
    original_end=2*model["pulse_cutoff"]/model["pulse_fwidth"]
    for port in names:
        passed=True
        for kind in ("reference","device"):
            key=port+"-"+kind;record=read(g/(key+".json"));perf=record["performance"]
            if record["archive_sha256"]!=digest(g/(key+".npz")) or perf["platform"]!="gpu" or "NVIDIA" not in perf["device_kind"]:
                raise ValueError("Native stage or device identity changed.")
            if perf["grid_shape"]!=modes["grid"] or perf["steps"]!=record["time_steps"] or perf["synchronized_step_seconds"]<=0:
                raise ValueError("Native GPU grid or measured step timing is inconsistent.")
            elapsed=record["history"][-1]["time_fs"]*.299792458-original_end
            passed=passed and record["settled"] and elapsed>=min_after
            stages.append(dict(name=key,elapsed_after_pulse_um_c=elapsed,settled=record["settled"],
                archive_sha256=record["archive_sha256"],source_profile_sha256=record["source_profile_sha256"],
                yee_component_grid_sha256=record["yee_component_grid_sha256"],history=record["history"],
                performance=perf,mode_neff=record["mode_neff"][port]))
            if kind=="device" and record["yee_component_grid_sha256"]!=modes["full_tensor_sha256"]:
                raise ValueError("The measured GPU grid differs from the independently prepared CPU mask.")
        settled[port]=bool(passed)
    checks=nreport["valid_bins"];numeric=read(prior)["cross_mesh"];limits=numeric["limits"]
    mesh_checks={(round(float(q[0]),12),q[1]):q[4] for q in numeric["samples"]}
    rows=[];counts={}
    for i,wave in enumerate(wavelengths):
        for out,pout in enumerate(names):
            for inc,pin in enumerate(names):
                channel=f"S{out+1}{inc+1}"
                x,y=measured[i,out,inc],expected[i,out,inc]
                px,py=abs(x)**2,abs(y)**2
                power_delta=float(px-py);complex_delta=float(abs(x-y))
                strong=min(px,py)>limits["weak_power_threshold"]
                source_ok=bool(valid[inc] and settled[pin] and checks[i] and abs(reference_power[i,inc]-1)<=.03)
                native_ok=source_ok and report["sampled_setup_checks_passed"]
                meep_mesh=mesh_checks[round(float(wave),12),channel]
                reason=None
                if not native_ok:
                    reason="Native settling, source, reference throughput or matrix checks remain open."
                elif not strong:
                    reason="At least one independently measured modal power is below the registered floor."
                elif meep_mesh!="pass":
                    reason="The corresponding independent Meep comparison remains mesh-sensitive."
                phase=float(np.angle(x*y.conjugate())) if reason is None else None
                tests=dict(power=abs(power_delta)<=limits["power_tolerance"],complex=complex_delta<=limits["complex_tolerance"],
                    weak=(complex_delta<=limits["weak_complex_tolerance"]) if not strong else None,
                    phase=(abs(phase)<=limits["phase_tolerance_rad"]) if phase is not None else None)
                status='inconclusive' if not native_ok else 'fail' if any(t is False for t in tests.values()) else 'inconclusive' if strong and phase is None else 'pass'
                counts[status]=counts.get(status,0)+1
                rows.append(dict(wavelength_um=float(wave),channel=channel,outgoing=pout,incoming=pin,
                    fdtdx=pairs(x),meep_serial=pairs(y),meep_inline=pairs(previous[i,out,inc]),
                    power_fdtdx=float(px),power_meep=float(py),signed_power_difference=power_delta,complex_difference=complex_delta,
                    strong=bool(strong),meep_mesh_status=meep_mesh,reported_phase_difference_rad=phase,
                    phase_withheld_reason=reason,tests=tests,status=status))
    transport=root/"transported-source"
    original_sources=read(transport/"native-source-sha256.json")
    if any(digest(transport/name)!=expected for name,expected in original_sources.items()):
        raise ValueError("The transported native worker or immutable geometry bytes changed.")
    field_check=read(root/"reproject-r16.json")
    if field_check["full_tensor_sha256"]!=modes["full_tensor_sha256"]:
        raise ValueError("The independent E/H reconstruction used another material grid.")
    archives={s["name"]:s["archive_sha256"] for s in stages}
    if {s["stage"]:s["archive_sha256"] for s in field_check["input_fields"]}!=archives:
        raise ValueError("The independent E/H reconstruction used different CUDA fields.")
    field_error=float(np.max(abs(decode(field_check["independent_matrix"])-measured)))
    if field_error>2e-5 or abs(field_error-field_check["matrix_max_abs_difference"])>1e-10:
        raise ValueError("The independent GPU field projection differs from the retained complex matrix.")
    with (root/"gpu-telemetry.csv").open() as f:
        board=list(csv.DictReader(f))
    if len(board)<2:
        raise ValueError("At least two contemporaneous physical board measurements are required.")
    board_peaks={k:max(float(r[k]) for r in board) for k in board[0] if k!="utc"}
    resources=dict(total_steps=sum(s["performance"]["steps"] for s in stages),
        cuda_event_elapsed_seconds=sum(s["performance"]["cuda_event_elapsed_seconds"] for s in stages),
        exclusive_kernel_seconds=None,
        board=dict(samples=len(board),start_utc=board[0]["utc"],end_utc=board[-1]["utc"],peaks=board_peaks,
            coverage="First partial stage through final process exit; board-wide sampled values.",raw_sha256=digest(root/"gpu-telemetry.csv")))
    return dict(schema="isophotonix-two-coupler-fdtdx-gpu-evidence-v1",transported_source_sha256=original_sources,protocol_sha256=digest(Path('docs/verification/hierarchy-fdtdx-protocol.json')),
        mask=mask,source=provenance,solver=dict(actual_device=gp["actual_device"],device_name=gp["device_name"],versions=gp["versions"],
            numerical_sha256=gp["numerical_sha256"],native_meep_archive=ref["array_sha256"],native_meep_monitor_archives=projections["native_archive_sha256"]),
        ports=report["sampled_ports"],material_model=gp["material_model"],wavelength_um=wavelengths.tolist(),reference_power=reference_power.tolist(),
        setup=report["sampled_setup_checks"],native_cpu_through_max_power_error=cpu["power_error"],
        compared_meep_source=projections["method"],thresholds=limits,counts=counts,samples=rows,stages=stages,
        synchronized_gpu_seconds=sum(s["performance"]["synchronized_step_seconds"] for s in stages),
        gpu_compile_seconds=sum(s["performance"]["compile_seconds"] for s in stages),gpu_mesh_count=1,resources=resources,independent_raw_projection=field_check,
        qualification="Independent fixed-mesh cross-engine comparison. Cross-mesh CUDA phase qualification requires a second GPU mesh.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","meep","fixture","prior","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(compare(a.root,a.meep,a.fixture,a.prior),separators=(",",":"),allow_nan=False)+"\n")
