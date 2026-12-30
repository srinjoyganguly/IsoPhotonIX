"""Check frozen ring z-registration forecasts against native fixed-port responses."""
import argparse
from hashlib import sha256
import gzip
import json
import math
from pathlib import Path

import numpy as np

from scripts import prepare_ring_grid_z as spec
from scripts import ring_grid_state as state
from scripts.loaded_ring_x_registration import digest, key, read
from scripts.loaded_ring_x_spectra import (WAVES, CHANNELS, EXACT_ANSYS, MODE_WAVELENGTH,
                                         FRACTIONS, extract, native, straight, peaks)
from scripts.qualify_loaded_ring_x_registration import temporal_failure
from scripts.review_finer_ring_r28 import comparison
from scripts.review_ring_azimuthal import performance
from scripts.ring_grid_z import ROLES, checked_parent, RECEIPTS

RETRY = spec.EV/"ring-grid-z-retry.json"
PARENTS = {r:spec.EV/RECEIPTS[r] for r in (24,28)}
FAILED = "28-first-allocation"
FORBIDDEN = ("failed to allocate", "out of memory", "resource_exhausted","cuda_error_out_of_memory",
             "allocation failed","memoryerror","oom when allocating")


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def record(path):
    return json.loads(path.read_bytes())


def restart(home, receipt, raw):
    folder=home/"restart"
    report=receipt["native"]["restart"]
    marker,witness=folder/"resume.json",folder/"pilot.json"
    m,p=record(marker),record(witness)
    b=m["binding"]
    clock=receipt["native"]["performance"]
    mesh=receipt["config"]["geometry"]["resolution"]
    source=dict(certificate=digest(home/"certificate.json"),versions=receipt["versions"],
                source=receipt["frozen_sources_sha256"],lower=read(home,key(mesh,ROLES[0]))[0]["arrays_sha256"])
    expected=dict(source=source,device=clock["device"],model=clock["device_kind"],stride={28:9,24:8}[mesh],
                  chunk=16,interval=2048,samples=len(raw["time_um_c"]))
    state.validate(m,expected)
    first=m["windows"][0]
    require(report["manifest"]==digest(marker) and report["pilot"]==digest(witness)
            and report["completed_windows"]==len(m["windows"])==(b["samples"]-1)//b["interval"]
            and b["stride"]*b["samples"]==clock["steps"]
            and digest(folder/m["state_file"])==m["state_sha256"]
            and p["source"]==b and p["observations"]==first["sha256"] and p["step"]==first["end"]
            and p["direct"]==p["reloaded"] and p["direct"] and p["extra_steps"]==b["stride"]*b["chunk"],
            "Missing pilot or unverified restart")
    for window in m["windows"]:
        f=folder/window["file"]
        require(digest(f)==window["sha256"],"Changed signed prefix")
        ix=slice(window["start"]//b["stride"],window["end"]//b["stride"])
        with np.load(f,allow_pickle=False) as prefix:
            for src,k in (("projections","projections"),("probes","ring_Hz")):
                np.testing.assert_array_equal(prefix[src],raw[k][ix],strict=True)
            for src,k in (("snapshots","E_midplane_snapshots"),("times","snapshot_times_um_c")):
                np.testing.assert_array_equal(prefix[src],raw[k][:len(prefix[src])],strict=True)
    for key_,name in (("events","cuda_event_elapsed_seconds"),("synchronized","synchronized_step_seconds")):
        require(0<sum(w["performance"][key_] for w in m["windows"])<clock[name],"Inconsistent window clocks")
    return dict(report,first_step=p["step"],extra_steps=p["extra_steps"],pilot_wall_s=p["pilot_wall_s"],
                signatures=len(p["direct"]),windows=[[w["end"],w["sha256"]] for w in m["windows"]])


def inspect_log(home,mesh,failed):
    logs={}
    problems=[]
    for label in ("memory",*(key(mesh,r) for r in ROLES)):
        paths=sorted(home.glob(label+"-*.log"))
        require(paths,"Missing GPU log")
        for file in paths:
            contents=file.read_text()
            errors=[s for s in contents.splitlines() if any(k in s.lower() for k in FORBIDDEN)]
            problems.extend(errors)
            row=dict(sha=digest(file),allocation_errors=errors)
            if label!="memory":
                tag=file.with_suffix(".telemetry.json")
                if tag.exists():
                    tele=record(tag)
                    samples=np.array(tele["samples"],float)
                    expected=["wall_seconds","memory_used_MiB","memory_free_MiB","GPU_utilization_percent",
                              "board_power_W","temperature_C","SM_clock_MHz"]
                    require(tele["fields"]==expected and samples.ndim==2 and samples.shape[1]==len(expected)
                            and len(samples)>0 and np.isfinite(samples[:,[0,1,2,5]]).all()
                            and (np.diff(samples[:,0])>0).all(),"Missing or reordered telemetry")
                    row.update(telemetry=digest(tag),errors=tele["errors"],code=tele["returncode"],
                               samples=len(samples),wall=tele["wall_s"],max_temperature=float(samples[:,5].max()),
                               peak_mib=float(samples[:,1].max()),min_free_mib=float(samples[:,2].min()),
                               max_sample_interval=float(np.diff([0.,*samples[:,0],tele["wall_s"]]).max()))
                else:
                    row.update(errors=["No terminal board record"],code=None)
            logs[file.name]=row
    require(bool(problems)==failed,"Unexpected allocation status")
    return logs


def threshold(memory):
    ratios=[]
    for v in memory["roles"].values():
        peak=max(v["sampled_peak_global_mib"]-v["baseline_idle_used_mib"],
                 (v["allocator_peak_bytes_in_use"] or 0)/2**20)
        require(0<peak<=memory["total_mib"] and peak==v["peak_delta_used_for_estimate_mib"]
                and v["cells"]==math.prod(v["physical_model"]["shape"]),"Changed memory profile")
        ratios.append(1.4*peak*memory["candidate_cells"]/v["cells"]+2048)
    return max(ratios)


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
        c=cert["cases"][role]["0.0"]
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


def same_archive(a,b):
    with np.load(a,allow_pickle=False) as x,np.load(b,allow_pickle=False) as y:
        require(set(x.files)==set(y.files),"Native archive contents differ")
        changed=[]
        for name in sorted(x.files):
            p,q=x[name],y[name]
            if p.dtype!=q.dtype or p.shape!=q.shape or p.tobytes()!=q.tobytes():
                changed.append(name)
        return dict(fields=len(x.files),changed=changed)


def repeat(data,home,current):
    old=home.parent/FAILED
    attempt=audit(data,old,28,True)
    require(attempt["solver"]==current["solver"] and attempt["certificate"]==current["certificate"]
            and attempt["budget"]!=current["budget"],"Changed operator or reused a failed budget")
    require(not {s["acquisition_id"] for s in attempt["timing"].values()}.intersection(
            s["acquisition_id"] for s in current["timing"].values()),"Reused attempt or memory probe")
    left,right=attempt["restart"],current["restart"]
    require([w[0] for w in left["windows"]]==[w[0] for w in right["windows"]],"Missing signed prefixes")
    entries={}
    for role in ROLES:
        require(attempt["timing"][role]["acquisition_id"]!=current["timing"][role]["acquisition_id"],
                "Reused failed acquisition")
        entries[role]=same_archive(read(old,key(28,role))[1],read(home,key(28,role))[1])
    for step,_ in left["windows"]:
        file=Path("restart")/f"window-{step}.npz"
        entries[str(step)]=same_archive(old/file,home/file)
    a,b=[record(f/"restart/pilot.json")["direct"] for f in (old,home)]
    final=[record(f/"restart/resume.json")["state_sha256"] for f in (old,home)]
    return dict(initial=attempt,comparisons=entries,same_pilot=a==b,same_last_state=final[0]==final[1],
                passed=a==b and final[0]==final[1] and not any(e["changed"] for e in entries.values()))


def bounds(observed,forecasts):
    def one(interval):
        low,high=interval
        require(math.isfinite(low) and math.isfinite(high) and low<=high,"Invalid forecast")
        worst=max(abs(observed-low),abs(observed-high))
        return dict(range_nm=interval,worst_error_nm=worst,passed=worst<=.3000000001)
    return {k:one(v) for k,v in dict(forecasts,no_motion=[0.,0.]).items()}


def signed(v):
    return np.stack((v.real,v.imag),axis=-1).tolist()


def sample(row,wave):
    i=int(np.flatnonzero(WAVES==wave)[0])
    valid=row["phase_valid"][i]
    s=row["s_shared"][:,i]
    return dict(wavelength_um=wave,shared_s=signed(s),power=row["power"][:,i].tolist(),
                phase_rad=[float(np.angle(z)) if ok else None for z,ok in zip(s[-1],valid,strict=True)],
                phase_valid=valid.tolist(),power_valid=row["power_valid"][i].tolist(),
                floor=row["floor"][i].tolist())


def compare(x,y):
    a,b=x["s_shared"][-1],y["s_shared"][-1]
    pm=x["power_valid"]&y["power_valid"]
    ph=x["phase_valid"]&y["phase_valid"]&(abs(a)>x["floor"])&(abs(b)>y["floor"])
    pk=[peaks(m)[1] for m in (x,y)]
    nm=1000*(pk[1]["wavelength_um"]-pk[0]["wavelength_um"])
    height=pk[1]["drop_power"]-pk[0]["drop_power"]
    changes=comparison(a,b,pm,ph)
    qualified=all(v["qualified"] for v in pk) and not any(temporal_failure(s) for s in (x,y))
    for i,name in enumerate(CHANNELS):
        for k in ("power","phase"):
            metric=changes[name][k]
            metric["excluded"]=len(WAVES)-metric["eligible"]
        weak=(~ph[:,i])&pm[:,i]
        changes[name]["phase_withheld_complex_max"]=float(abs((a-b)[weak,i]).max()) if weak.any() else None
    def all_pass(k):
        return all(v[k]["within_limit"]==v[k]["eligible"]>0 for v in changes.values())
    return dict(central_qualified=qualified,central_shift_nm=nm,central_height_change=height,
                central_pass=qualified and abs(nm)<=.3000000001 and abs(height)<=.02,
                powers_complete=bool(pm.all()),all_powers_pass=all_pass("power"),
                phase_pass_each_channel=all_pass("phase"),channels=changes)


def decomposition(half,zero):
    require(half!=0 and np.isfinite([half,zero]).all(),"No signed baseline")
    fraction=1-zero/half
    return dict(half_nm=half,zero_nm=zero,D_nm=zero-half,reduction_fraction=fraction,
                sign_reversed=bool(zero*half<0),partial_sensitivity=bool(.5<=fraction<=1.))


def solve(folder,r,public):
    from scripts.phase_ring_basis import central_overlaps,project_modes
    from scripts.phase_component_comparison import optical_sfile
    lo,hi,dev=[native(folder,r,k) for k in ROLES]
    controls=[straight(v) for v in (lo,hi)]
    response=extract(dev,*controls)
    fixed=extract(dict(dev,signals=dev["fixed_signals"]),*[
        straight(dict(v,signals=v["fixed_signals"])) for v in (lo,hi)])
    g=dev["receipt"]["config"]["geometry"]
    dz=g["vertical_center_shift_cells"]/r
    profiles=[(f,[c[0],c[1],c[2]+dz],eh) for f,c,eh in project_modes(public/"ansys-loaded-ring.fsp")]
    with np.load(read(folder,key(r,ROLES[0]))[1],allow_pickle=False) as raw:
        basis=dict(basis_wavelength_um=raw.get("projection_wavelengths_um",np.array([1.49,1.52,1.55,1.58,1.61])))
        for i in range(4):
            for comp in "EH":
                k=f"basis_{comp}_{i}"
                basis["device_"+k]=raw[k]
    overlap=central_overlaps(profiles,g,basis)
    calibrated=all(v["overlap_magnitude"]>=.99 and abs(v["overlap_phase_rad"])<=.02 and
                   v["native_aperture_to_full_filed_power"]>=.95 for v in overlap)
    vf=public/"ansys-four-port.txt"
    filed=record(PARENTS[28])
    require(digest(vf)==filed["vendor_s_source_sha256"],"Different vendor port data")
    v,phase,inside=optical_sfile(vf,"ring",WAVES)
    pm=inside[:,None]&fixed["power_valid"]
    ph=calibrated&phase&fixed["phase_valid"]
    transport=fixed["s_vendor_planes"][-1]
    vendor=comparison(transport,v,pm,ph)
    i=int(np.flatnonzero(WAVES==EXACT_ANSYS)[0])
    pk=peaks(response)
    err=1000*(pk[1]["wavelength_um"]-EXACT_ANSYS)
    delta=pk[1]["drop_power"]-filed["central"]["published_power"]
    trigger=temporal_failure(response)
    report=dict(peaks=pk,temporal_failure=trigger,stability=response["stability"],
                vendor=dict(filed_um=EXACT_ANSYS,peak_error_nm=err,peak_height_error=delta,
                peak_pass=bool(pk[1]["qualified"] and not trigger and abs(err)<=.30 and abs(delta)<=.02),
                fixed_basis_qualified=calibrated,overlaps=overlap,comparison=vendor,
                at_filed_peak=dict(transported_s=signed(transport[i]),filed_s=signed(v[i]),
                                   power_difference=(abs(transport[i])**2-abs(v[i])**2).tolist(),
                                   power_valid=pm[i].tolist(),phase_valid=ph[i].tolist())))
    return response,controls,report


def straight_checks(half,zero,forecast):
    i=int(np.flatnonzero(WAVES==MODE_WAVELENGTH)[0])
    require(forecast["lambda_um"]==MODE_WAVELENGTH,"Unsupported phase control")
    summary={}
    for label,a,b in zip(ROLES[:2],half,zero,strict=True):
        dn=(b["beta"][:,i]-a["beta"][:,i])*MODE_WAVELENGTH/(2*np.pi)
        errors={k:(dn-v["delta_n"]["straight"]).tolist() for k,v in forecast["control"].items()}
        ok=bool(a["valid"][i] and b["valid"][i])
        summary[label]=dict(delta_index=dn.tolist(),valid=ok,errors=errors,
                            passed=ok and max(abs(x) for row in errors.values() for x in row)<=.0005)
    return summary


def review(data):
    spec.check_forecast()
    public=data/"loaded-ring-x-registration-preflight"
    forecasts=record(spec.FORECAST)["meshes"]
    measured,report,centres={}, {}, {EXACT_ANSYS}
    for r in (28,24):
        folder=data/"ring-grid-z"/str(r)
        parent=checked_parent(data,r)
        forecast=forecasts[str(r)]
        require(digest(PARENTS[r])==forecast["parent_receipt_sha256"],"Different signed parent spectrum")
        audit_data=audit(data,folder,r)
        if r==28:
            audit_data["repeat"]=repeat(data,folder,audit_data)
        half,controls,old=solve(parent,r,public)
        zero,translated,new=solve(folder,r,public)
        require([p["wavelength_um"] for p in old["peaks"]]==forecast["peaks_um"],"Parent peaks do not replay")
        diff=compare(half,zero)
        dn=straight_checks(controls,translated,forecast)
        predictions=bounds(diff["central_shift_nm"],forecast["motion_zero_minus_half_nm"])
        centres.update(a["peaks"][1]["wavelength_um"] for a in (old,new))
        report[r]=dict(audit=audit_data,ports=spec.verify_ports(data,r),straight=dn,
                       half=old,zero=new,zero_minus_half=diff,predictions=predictions)
        measured[r]=dict(half=half,zero=zero)
    ids=[a["acquisition_id"] for r in report.values() for a in r["audit"]["timing"].values()]
    require(len(set(ids))==10,"Reused a registered stage across meshes")
    for r in measured:
        for z,x in measured[r].items():
            report[r][z]["selected"]=[sample(x,w) for w in sorted(centres)]
    cross={z:compare(measured[24][z],measured[28][z]) for z in ("half","zero")}
    D=decomposition(*(cross[k]["central_shift_nm"] for k in ("half","zero")))
    controls=all(c["passed"] for row in report.values() for c in row["straight"].values())
    temporal=all(row["zero_minus_half"]["central_qualified"] for row in report.values())
    clean=report[28]["audit"]["repeat"]["passed"]
    target=cross["zero"]
    eligible=controls and temporal and clean
    return dict(protocol=digest(spec.PLAN),retry=digest(RETRY),forecast=digest(spec.FORECAST),
                source=digest(Path(__file__)),channels=CHANNELS,bins=len(WAVES),prefixes=FRACTIONS,
                shared_um=[-3.85,3.85,-3.85,3.85],vendor_planes_um=[-4.2,4.2,-4.2,4.2],
                meshes=report,r28_minus_r24=cross,drift=D,straight_pass=controls,
                central_time_pass=temporal,repeat_pass=clean,eligible=eligible,
                partial_supported=eligible and D["partial_sensitivity"],
                zero_strict_pass=eligible and all(target[k] for k in (
                    "central_pass","powers_complete","all_powers_pass","phase_pass_each_channel")),
                scope="No phase is inferred at excluded samples. A channel with no eligible phase cannot count as a full four-port pass.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    result=review(args.data.resolve())
    body=json.dumps(result,allow_nan=False,separators=(',',':')).encode()
    with args.output.open("xb") as f:
        f.write(gzip.compress(body,mtime=0))
    print(result["drift"],result["eligible"],result["zero_strict_pass"])
