"""Compare two independent NVIDIA and Meep four-port meshes with their original fields and physical planes."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from scripts.summarize_fdtdx_hierarchy import decode, digest, pairs, read

from backend.hierarchy_gpu_evidence import RESULT, cut_bytes
from hashlib import sha256

PROTOCOL=Path("docs/verification/hierarchy-fdtdx-refinement-protocol.json")
RELATIVE=Path("docs/verification/hierarchy-relative-port-phase-protocol.json")
FIXTURE=Path("examples/hierarchical-coupler/direct-em.json")


def compare_pair(a,b,limits,*,phase_allowed=True):
    power_a,power_b=abs(a)**2,abs(b)**2
    strong=min(power_a,power_b)>limits["weak_power_threshold"]
    delta=abs(a-b)
    phase=float(np.angle(a*b.conjugate())) if strong and phase_allowed else None
    tests={"power":bool(abs(power_a-power_b)<=limits["power_tolerance"]),
           "complex":bool(delta<=limits["complex_tolerance"]),
           "weak":bool(delta<=limits["weak_complex_tolerance"]) if not strong else None,
           "phase":bool(abs(phase)<=limits["phase_tolerance_rad"]) if phase is not None else None}
    status="fail" if any(v is False for v in tests.values()) else "inconclusive" if strong and phase is None else "pass"
    return dict(power_a=float(power_a),power_b=float(power_b),signed_power_difference=float(power_a-power_b),
                complex_difference=float(delta),strong=bool(strong),phase_difference_rad=phase,tests=tests,status=status)


def verified_sources(root,plan):
    source=root/"transported-source"
    hashes=read(source/"native-source-sha256.json")
    if hashes!=plan["model"]["physical_provenance"]["transported_source_sha256"]:
        raise ValueError("Finer acquisition source binding changed.")
    for name,sha in hashes.items():
        p=source/name
        if digest(p)!=sha:
            raise ValueError("An independently transported acquisition input changed.")
    return hashes


def physical_stages(root, mode, plan):
    stage_dir=root/"gpu-r20"
    if plan["device"]!="gpu" or plan["actual_device"].split(":")[0]!="cuda" or "NVIDIA" not in plan["device_name"]:
        raise ValueError("The explicitly chosen NVIDIA field was not used for the refined acquisition.")
    pml=mode["pml_cells"];expected_grid=[470,140,80]
    if mode["grid"]!=expected_grid or pml!=15:
        raise ValueError("The finer material control is not the registered lattice.")
    stages=[]
    for port in mode["ports"]:
        for kind in ("reference","device"):
            name=port["name"]+"-"+kind
            r=read(stage_dir/(name+".json"));perf=r["performance"]
            if r["archive_sha256"]!=digest(stage_dir/(name+".npz")):
                raise ValueError("A monitored CUDA field archive changed.")
            if perf["grid_shape"]!=expected_grid or perf["steps"]!=r["time_steps"] or perf["platform"]!="gpu":
                raise ValueError("Failure to identify all monitored finer-grid GPU stages.")
            if kind=="device" and r["yee_component_grid_sha256"]!=mode["full_tensor_sha256"]:
                raise ValueError("The independently prepared CPU material changed on the GPU.")
            stages.append(dict(name=name,archive_sha256=r["archive_sha256"],source_profile_sha256=r["source_profile_sha256"],
                               settled=r["settled"],history=r["history"],performance=perf,mode_neff=r["mode_neff"][port["name"]]))
    return stages


def relative_outputs(rows, directions, limits, controls):
    samples={(r["wavelength_um"],r["incoming"],r["outgoing"]):r for r in rows}
    result=[]
    for wave in dict.fromkeys(r["wavelength_um"] for r in rows):
        for source in directions:
            far=[p for p in directions if p["inward_sign"]==-source["inward_sign"]]
            bar=next(p for p in far if p["y"]==source["y"])
            cross=next(p for p in far if p["y"]!=source["y"])
            a=samples[wave,source["name"],bar["name"]];b=samples[wave,source["name"],cross["name"]]
            changes={};q={};strong=True
            for mode in ("fdtdx_r16","fdtdx","meep_serial_r16","meep_serial"):
                t,c=complex(*a[mode]),complex(*b[mode])
                strong=strong and min(abs(t)**2,abs(c)**2)>limits["weak_power_threshold"]
                value=c*t.conjugate()
                q[mode]=value/abs(value) if abs(value)>0 else None
            for key,first,last in (("cuda_mesh","fdtdx","fdtdx_r16"),("meep_mesh","meep_serial","meep_serial_r16"),
                                   ("cross_r16","fdtdx_r16","meep_serial_r16"),("cross_r20","fdtdx","meep_serial")):
                changes[key]=float(np.angle(q[first]*q[last].conjugate())) if strong else None
            passed=all(v is not None and abs(v)<=limits["phase_tolerance_rad"] for v in changes.values())
            status="pass" if passed else "fail"
            if not controls or not strong:status="inconclusive"
            result.append(dict(wavelength_um=wave,incoming=source["name"],bar=bar["name"],cross=cross["name"],
                               normalized_cross_bar={k:pairs(v) if v is not None else None for k,v in q.items()},
                               wrapped_changes_rad=changes,passed_power_floor=bool(strong),status=status))
    return dict(protocol_sha256=digest(RELATIVE),rows=result,counts=dict(Counter(r["status"] for r in result)),
                identity="Relative phase of two outputs from the same launch, under the same modal gauges. Absolute scattering phases keep their independent qualification.")


def compare(root,meep):
    data=cut_bytes(Path.cwd(),RESULT)
    coarse=json.loads(data);cfg=read(FIXTURE);limits=coarse["thresholds"]
    plan=read(root/"gpu-r20/run.json");gpu=read(root/"gpu-r20/report.json")
    provenance=plan["model"].copy();binding=provenance.pop("physical_provenance")
    if plan["resolution"]!=20 or plan["material_model"]!="polygon-area" or provenance!=cfg["study"]["model"] or plan["after_source_cap_um_over_c"]!=300:
        raise ValueError("Finer GPU model or numerical grid differs from the registered physical model.")
    for file,key in (("mask.json","geometry_audit_sha256"),("cpu-modes.json","native_basis_sha256"),("cpu-through.json","cpu_through_sha256")):
        if digest(root/file)!=binding[key]:
            raise ValueError("A registered CPU physical or source calibration changed.")
    mask=read(root/"mask.json");modes=read(root/"cpu-modes.json");lead=read(root/"cpu-through.json")
    if not (mask["mask_sha256"]==binding["mask_sha256"]==coarse["mask"]["mask_sha256"] and lead["archive_sha256"]==digest(root/"cpu-through.npz")
            and lead["power_error"]<=.03 and lead["stage"]["settled"] and digest(PROTOCOL)==binding["protocol_sha256"]):
        raise ValueError("Mask identity or finer CPU straight reference differs from its acquisition.")
    sources=verified_sources(root,plan)
    stages=physical_stages(root,modes,plan)
    mcfg=read(meep/"config.json");mr=read(meep/"report.json");fresh=read(root/"meep-r20-fresh.json")
    if mcfg["model"]!=provenance or mcfg["resolution"]!=20 or mr["arrays_sha256"]!=digest(meep/"arrays.npz"):
        raise ValueError("Meep lead geometry, resolution or retained native arrays differ.")
    names=[p["name"] for p in cfg["study"]["model"]["ports"]]
    if names!=gpu["port_order"] or names!=mr["input_ports"] or names!=[s["launch"] for s in fresh["columns"]]:
        raise ValueError("Port ordering differs between the native modal projections.")
    if not(gpu["wavelength_um"]==fresh["wavelength_um"]==coarse["wavelength_um"]==mr["wavelength_um"]):
        raise ValueError("Native physical frequencies differ between the compared matrices.")
    for c in fresh["columns"]:
        file=c["launch"]+"-monitors.npz"
        if c["arrays_sha256"]!=digest(meep/file) or mr["native_monitor_sha256"][file]!=c["arrays_sha256"]:
            raise ValueError("A finer native Meep E/H archive changed.")
    repro=read(root/"reproject-r20.json")
    if {r["stage"]:r["archive_sha256"] for r in repro["input_fields"]}!={s["name"]:s["archive_sha256"] for s in stages}:
        raise ValueError("The acquired and reprojected GPU archives differ.")
    measured=decode(gpu["s"]);direct=np.stack([decode(c["s"]) for c in fresh["columns"]],axis=-1)
    with np.load(root/"gpu-r20/arrays.npz",allow_pickle=False) as a:
        if not np.array_equal(a["s"],measured) or np.max(abs(decode(repro["independent_matrix"])-measured))>2e-5:
            raise ValueError("The independent CPU projection, original GPU matrix or compact representation differ.")
    settled=all(s["settled"] for s in stages)
    pulse_end=2*provenance["pulse_cutoff"]/provenance["pulse_fwidth"]
    min_after=cfg["study"]["minimum_ringdown"]
    controls=bool(settled and gpu["sampled_setup_checks_passed"] and mr["passed"] and all(mr["valid_bins"])
                  and all(s["history"][-1]["time_fs"]*.299792458-pulse_end>=min_after for s in stages))
    old={(r["wavelength_um"],r["outgoing"],r["incoming"]):r for r in coarse["samples"]}
    rows=[]
    for i,wave in enumerate(gpu["wavelength_um"]):
        for out,pout in enumerate(names):
            for inc,pin in enumerate(names):
                first=old[wave,pout,pin]
                x,y=measured[i,out,inc],direct[i,out,inc]
                gc=compare_pair(x,complex(*first["fdtdx"]),limits)
                mc=compare_pair(y,complex(*first["meep_serial"]),limits)
                qualified=controls and gc["strong"] and mc["strong"] and gc["status"]==mc["status"]=="pass"
                cross=compare_pair(x,y,limits,phase_allowed=qualified)
                if not controls:cross["status"]="inconclusive"
                reason=None
                if not controls:reason="The independent native setup checks remain open."
                elif not cross["strong"]:reason="At least one power falls below the registered floor."
                elif not qualified:reason="The signed complex amplitude is mesh-sensitive in one or both solvers."
                rows.append(dict(wavelength_um=wave,incoming=pin,outgoing=pout,channel=f"S{out+1}{inc+1}",fdtdx=pairs(x),
                                 meep_serial=pairs(y),fdtdx_r16=first["fdtdx"],meep_serial_r16=first["meep_serial"],
                                 gpu_mesh=gc,meep_mesh=mc,cross_engine=cross,reported_phase_difference_rad=cross["phase_difference_rad"],
                                 phase_withheld_reason=reason))
    with (root/"gpu-telemetry.csv").open() as f:
        board=list(csv.DictReader(f))
    if not board:raise ValueError("No sampled NVIDIA board telemetry.")
    perfs=[s["performance"] for s in stages]
    resources=dict(total_steps=sum(p["steps"] for p in perfs),grid=modes["grid"],cells=perfs[0]["cells"],
                   synchronized_gpu_seconds=sum(p["synchronized_step_seconds"] for p in perfs),
                   compile_seconds=sum(p["compile_seconds"] for p in perfs),
                   cuda_event_elapsed_seconds=sum(p["cuda_event_elapsed_seconds"] for p in perfs),exclusive_kernel_seconds=None,
                   board=dict(samples=len(board),start_utc=board[0]["utc"],end_utc=board[-1]["utc"],
                              peaks={k:max(float(r[k]) for r in board) for k in board[0] if k!="utc"},
                              raw_sha256=digest(root/"gpu-telemetry.csv")))
    return dict(schema="isophotonix-two-coupler-refinement-v1",mask_sha256=mask["mask_sha256"],coarse_sha256=sha256(data).hexdigest(),
                protocol_sha256=digest(PROTOCOL),transported_source_sha256=sources,source=binding,cpu_mask=mask,cpu_modes=modes,
                cpu_reference=lead,meep_config_sha256=digest(meep/"config.json"),meep_archive_sha256=mr["arrays_sha256"],
                meep_native_field_sha256=mr["native_monitor_sha256"],meep_projection_sha256=digest(root/"meep-r20-fresh.json"),
                version=plan["versions"],device=plan["device_name"],ports=gpu["sampled_ports"],thresholds=limits,native_gates=controls,
                samples=rows,relative_outputs=relative_outputs(rows,provenance["ports"],limits,controls),results={key:dict(Counter(r[key]["status"] for r in rows)) for key in ("gpu_mesh","meep_mesh","cross_engine")},
                native_checks=gpu["sampled_setup_checks"],stages=stages,resources=resources,independent_raw_projection=repro)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","meep","output"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    args.output.write_text(json.dumps(compare(args.root,args.meep),allow_nan=False,separators=(",",":"))+"\n")
