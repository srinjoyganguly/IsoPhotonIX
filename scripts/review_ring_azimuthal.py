"""Resolve frequency-selected clockwise and counterclockwise field components inside a loaded ring."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from scripts.loaded_ring_x_registration import ROOT, digest, key, read
from scripts.loaded_ring_x_spectra import EXACT_ANSYS, FRACTIONS, extract, native, peaks, straight
from scripts.ring_azimuthal_receiver import ANGLES, OFFSETS, angular_spectrum, direction_cell, synthetic, temporal_phasors

PROTOCOL=ROOT/"docs/verification/ring-frequency-azimuth-protocol.json"
ROLES=("bottom-reference","top-reference","plus-half")


def validate_neutrality(parent,data,evidence):
    prior=json.loads(evidence.read_bytes())
    checks={}
    current={}
    for role in ROLES:
        old,op=read(parent,key(20,role))
        new,npz=read(data,key(20,role))
        same_source=old["source_and_offsets_sha256"]==new["source_and_offsets_sha256"]
        same_basis=old["basis_sha256"]==new["basis_sha256"]
        same_material=old["native"]["material_sha256"]==new["native"]["material_sha256"]
        same_operator=old["native"].get("reciprocal_operator")==new["native"].get("reciprocal_operator")
        with np.load(op) as a,np.load(npz) as b:
            if a["projections"].shape!=b["projections"].shape or not np.array_equal(a["time_um_c"],b["time_um_c"]):
                raise ValueError("The observation changed sampling times or the port basis.")
            checks[role]=dict(frozen_source_matches=same_source,basis_matches=same_basis,material_matches=same_material,
                              operator_matches=same_operator,max_raw_port_change=float(abs(a["projections"]-b["projections"]).max()),
                              max_original_Hz_change=float(abs(a["ring_Hz"]-b["ring_Hz"]).max()),
                              native_fields_sha256=digest(npz))
        current[role]=native(data,20,role)
    row=extract(current["plus-half"],straight(current["bottom-reference"]),straight(current["top-reference"]))
    spect=parent/"z-registered-spectra.npz"
    if digest(spect)!=prior["dense_local_spectra_sha256"]:
        raise ValueError("The original complex spectrum differs from its public physical receipt.")
    with np.load(spect) as original:
        valid=original["native_power_mask"]
        error=abs(row["s_shared"]-original["common_s"])
        maximum=float(error[:,valid].max())
        lost=int(np.sum(valid&~row["power_valid"]))
    p0=prior["all_three_peaks"]
    p1=peaks(row)
    center_move=abs(p1[1]["wavelength_um"]-p0[1]["wavelength_um"])*1000
    passed=all(all(j[k] for k in ("frozen_source_matches","basis_matches","material_matches","operator_matches")) for j in checks.values())
    passed=bool(passed and maximum<=1e-4 and lost==0 and center_move<=.1+1e-10 and all(p["qualified"] for p in p1))
    return dict(parent_optical_receipt_sha256=digest(evidence),checks=checks,maximum_complex_S_change=maximum,
                lost_parent_power_validity_samples=lost,all_three_peaks=p1,central_peak_shift_nm=center_move,pass_observer_neutrality=passed)


def frequency(times,fields,lam):
    phasors=np.stack([temporal_phasors(times,fields,lam,f) for f in FRACTIONS])
    pairs=[]
    for fi in range(len(FRACTIONS)):
        for ri in range(len(OFFSETS)):
            coeff=angular_spectrum(phasors[fi,ri])
            groups={m:abs(coeff[m])**2+abs(coeff[-m])**2 for m in range(18,31)}
            leading=max(groups,key=groups.get)
            data=direction_cell(phasors[fi,ri],leading)
            data.update(time_fraction=FRACTIONS[fi],radial_offset_um=OFFSETS[ri])
            pairs.append(data)
    orders={c["m"] for c in pairs}
    same_order=len(orders)==1
    weight=min(v["weight"] for v in pairs)
    subsampling=max(v["subsampling_complex_residual"] for v in pairs)
    spreads={}
    powers={}
    for r in OFFSETS:
        cells=[c for c in pairs if c["radial_offset_um"]==r]
        ratios=[complex(*c["ratio_real_imag"]) for c in cells]
        spreads[str(r)]=max(abs(a-b) for a,b in itertools.combinations(ratios,2)) if len({c["m"] for c in cells})==1 else None
        powers[str(r)]=[c["negative_positive_squared_amplitude"] for c in cells]
    sampling=all(v is not None and v<=.03 for v in spreads.values()) and subsampling<=.03
    qualified=bool(same_order and weight>=.5 and sampling)
    phases=[]
    for c in pairs:
        err=spreads[str(c["radial_offset_um"])]
        ratio=complex(*c["ratio_real_imag"])
        above=qualified and abs(ratio)>=3*max(c["subsampling_complex_residual"],err if err is not None else float("inf"))
        phases.append(bool(above))
        c["counter_phase_rad"]=float(np.angle(ratio)) if above else None
    return dict(wavelength_um=lam,dominant_orders=sorted(orders),minimum_paired_fraction=weight,
                maximum_subsample_difference=subsampling,window_spread_by_radius=spreads,paired_mode_qualified=qualified,
                counter_phase_qualified_all_samples=all(phases),negative_positive_squared_ratio_by_radius=powers,samples=pairs)


def performance(data):
    fields=("acquisition_id","device_kind","grid_shape","cells","steps","dt_seconds","spacing_um","simulated_time_fs",
            "cuda_event_elapsed_seconds","synchronized_step_seconds","compile_seconds","kernel_active_seconds","stage_through_steps_seconds","setup_seconds")
    memory=json.loads((data/"fresh-memory.json").read_bytes())
    mesh=memory["candidate_mesh"]
    baseline=memory["baseline_mesh"]
    timings={}
    for k,d in memory["roles"].items():
        pf=d["performance"]
        timings[f"r{baseline}-memory-"+k]={i:pf[i] for i in fields}
        timings[f"r{baseline}-memory-"+k].update(wall_s=pf["stage_through_steps_seconds"],wall_scope="native setup through final step")
    for r in ROLES:
        m,archive=read(data,key(mesh,r));pf=m["native"]["performance"]
        tags=[json.loads(p.read_bytes()) for p in data.glob(key(mesh,r)+"-*.telemetry.json")]
        matches=[d for d in tags if d["returncode"]==0 and d["stage_sha256"]==digest(data/(key(mesh,r)+".json"))]
        if len(matches)!=1:raise ValueError("Missing matching board measurements.")
        telemetry=matches[0]
        timings[r]={i:pf[i] for i in fields}
        timings[r].update(wall_s=m["wall_s_through_field_export"],wall_scope="native through field export",
                          worker_wall_s=telemetry["wall_s"],field_sha256=digest(archive),
                          source_hashes=m["source_and_offsets_sha256"],mode_hashes=m["basis_sha256"],
                          admitted_required_free_mib=m["fresh_memory_admission"]["required_with_reserve_mib"],
                          free_at_stage_launch_mib=m["fresh_memory_admission"]["available_at_launch_mib"])
    return timings


def run(parent,data,physical_receipt):
    guard=synthetic()
    if not guard["pass_control"]:
        raise ValueError("Temporal/spatial sign control failed.")
    neutral=validate_neutrality(parent,data,physical_receipt)
    actual,path=read(data,key(20,"plus-half"))
    with np.load(path) as a:
        t=a["time_um_c"];fields=a["azimuth_Hz"]
        if fields.shape!=(len(t),len(OFFSETS),ANGLES) or not np.array_equal(a["azimuth_theta_rad"],2*np.pi*np.arange(ANGLES)/ANGLES):
            raise ValueError("Native time and angle samples do not match the registered observer.")
        spectrum={label:frequency(t,fields,lam) for label,lam in [*zip(("blue","central","red"),[p["wavelength_um"] for p in neutral["all_three_peaks"]]),("filed",EXACT_ANSYS)]}
        radii=a["azimuth_radii_um"].tolist()
    return dict(protocol_sha256=digest(PROTOCOL),source_sha256=digest(Path(__file__)),physical_native_receipt_sha256=digest(data/(key(20,"plus-half")+".json")),
                native_source_tree_sha256=actual["frozen_sources_sha256"],acquisition_id=actual["native"]["performance"]["acquisition_id"],
                material=actual["native"]["material_sha256"],native_radii_um=radii,complex_convention="Temporal +i omega t, angular amplitude of exp(+i m theta), theta=0 on physical +x. The Hz half-step cancels from the reported negative/positive ratio.",
                synthetic=guard,neutrality=neutral,frequencies=spectrum,native_timings=performance(data))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("parent","data","physical_receipt","output"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(run(a.parent,a.data,a.physical_receipt),indent=2,allow_nan=False)+"\n")
