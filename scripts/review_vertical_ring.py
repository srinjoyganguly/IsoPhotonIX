"""Reduce the matched z-registration device at its original physical planes with native masks."""
import argparse
import json
from pathlib import Path

import numpy as np
from hashlib import sha256
from backend.dataset_catalog import historical_report_bytes

from scripts.loaded_ring_x_registration import ROOT,archive,digest,key,read
from scripts.loaded_ring_x_spectra import CHANNELS,EXACT_ANSYS,MODE_WAVELENGTH,WAVES,extract,native,peaks,straight
from scripts.phase_component_comparison import optical_sfile
from scripts.phase_ring_basis import central_overlaps,project_modes
from scripts.qualify_loaded_ring_x_registration import channel_comparison,temporal_failure


def complex_pairs(a):
    return np.stack((a.real,a.imag),axis=-1).tolist()


def run(data,public,*,matched_wall=False,duration_scale=1):
    folder=ROOT/"docs"/"verification"
    certificate=json.loads((data/"certificate.json").read_bytes())
    mesh=certificate.get("mesh",24)
    if mesh not in (20,24):raise ValueError("Unexpected matched mesh.")
    protocol=folder/("ring-vertical-device-protocol.json" if mesh==24 else "ring-vertical-r20-device-protocol.json")
    if matched_wall:
        protocol=folder/("ring-matched-wall-device-protocol.json" if mesh==20 else "ring-matched-wall-r24-confirmation-protocol.json")
        qualification=folder/"ring-matched-wall.json"
        if certificate["static_qualification_sha256"]!=digest(qualification) or not json.loads(qualification.read_bytes())["admit_full_gpu"]:
            raise ValueError("Independent passive wall certification is missing.")
        if mesh==24:
            prior=json.loads((folder/"ring-matched-wall-device.json").read_bytes())
            if not prior["matched_wall_comparison"]["r20_registered_structural_remedy_pass"]:
                raise ValueError("The first optical wall test did not qualify a confirmation.")
    if duration_scale!=certificate.get("duration_scale",1):
        raise ValueError("Duration label differs from the frozen native pulse.")
    if duration_scale==2:
        if mesh!=24 or not matched_wall:raise ValueError("Unknown extended ring experiment.")
        protocol=folder/"ring-r24-duration-protocol.json"
    def native_key(role):
        return key(mesh,role,duration_scale if role=="plus-half" else 1)
    if certificate["protocol_sha256"]!=digest(protocol):raise ValueError("Material certificate differs from protocol.")
    tag=key(mesh,"plus-half")
    prereg=folder/"ring-vertical-registration.json";predict=json.loads(prereg.read_bytes())
    if not predict["schedule_full_r24"]:raise ValueError("The matched physical prediction did not qualify.")
    base=folder/"loaded-ring-x-registration.json";old=json.loads(base.read_bytes())["cases"][tag]
    original,_=archive(mesh);vpeak=original["vendor_comparison"]["published_drop_resonances"][1]
    curve=public/"ansys-four-port.txt";file=public/"ansys-loaded-ring.fsp"
    vendor,phase_inside,inside=optical_sfile(curve,"ring",WAVES)
    lower=native(data,mesh,"bottom-reference");upper=native(data,mesh,"top-reference");device=native(data,mesh,"plus-half",duration_scale)
    record=device["receipt"];ref=lower["receipt"];g=record["config"]["geometry"]
    if g["vertical_center_shift_cells"]!=.5 or record["source_reference_id"]!=ref["native"]["performance"]["acquisition_id"]:
        raise ValueError("Device source was not frozen from the matched translated reference.")
    if record["basis_sha256"]!=ref["basis_sha256"] or record["source_and_offsets_sha256"]!=ref["source_and_offsets_sha256"]:
        raise ValueError("Device and matched lower reference use different launch or mode basis.")
    _,path=read(data,key(mesh,"bottom-reference"))
    with np.load(path) as a:
        basis={"basis_wavelength_um":a.get("projection_wavelengths_um",np.array([1.49,1.52,1.55,1.58,1.61]))}
        for i in range(4):
            for k in "EH":basis[f"device_basis_{k}_{i}"]=a[f"basis_{k}_{i}"]
    # central_overlaps maps the original native silicon center z=0 to filed z=.09.
    # The physical native core now moves +dz/2 along fixed native monitor axes.
    # Translate the filed sampling axes by the same amount before evaluating its field.
    delta=g["vertical_center_shift_cells"]/mesh
    translated=[(f,[ax[0],ax[1],ax[2]+delta],eh) for f,ax,eh in project_modes(file)]
    overlaps=central_overlaps(translated,g,basis)
    basis_ok=all(v["overlap_magnitude"]>=.99 and abs(v["overlap_phase_rad"])<=.02 and v["native_aperture_to_full_filed_power"]>=.95 for v in overlaps)
    bottom,top=straight(lower),straight(upper)
    fr_bottom,fr_top=[straight(dict(r,signals=r["fixed_signals"])) for r in (lower,upper)]
    row=extract(device,bottom,top)
    fixed=extract(dict(device,signals=device["fixed_signals"]),fr_bottom,fr_top)
    pmask=fixed["power_valid"]&inside[:,None];phmask=fixed["phase_valid"]&phase_inside&basis_ok
    new=peaks(row);center=new[1];lc=center["wavelength_um"];before=old["native_peaks"][1]
    movement=1000*(lc-before["wavelength_um"]);target=vpeak["read_peak_um"]
    remaining=1000*(lc-target);gain=1000*abs(before["wavelength_um"]-target)-abs(remaining)
    low,high=predict["summary"][str(mesh)]["conditional_shift_nm"]
    selected=[]
    for w in sorted(set((before["wavelength_um"],lc,MODE_WAVELENGTH,1.55,EXACT_ANSYS))):
        i=int(np.argmin(abs(WAVES-w)))
        selected.append(dict(wavelength_um=float(WAVES[i]),native_power=row["power"][-1,i].tolist(),
            commercial_power=(abs(vendor[i])**2).tolist(),native_common_s=complex_pairs(row["s_shared"][-1,i]),
            fixed_at_vendor_planes_s=complex_pairs(fixed["s_vendor_planes"][-1,i]),commercial_s=complex_pairs(vendor[i]),
            fixed_power_mask=pmask[i].tolist(),fixed_commercial_phase_mask=phmask[i].tolist(),
            native_phase_floor=row["floor"][i].tolist(),fixed_phase_floor=fixed["floor"][i].tolist(),fractional_window_power_error=row["power_window_error"][i].tolist()))
    polepath=data/"pole-qa"/(native_key("plus-half")+"-case.json")
    pole=json.loads(polepath.read_bytes())
    if pole["acquisition_id"]!=record["native"]["performance"]["acquisition_id"]:
        raise ValueError("Time-domain pole analysis belongs to a different device.")
    oldpfile=folder/"loaded-ring-poles.json"
    oldp=json.loads(oldpfile.read_bytes())
    def pole_summary(p):
        return {k:p[k] for k in ("central_candidates","verified_single_temporal_pole","linearity_check","standalone_FWHM_qualified",
            "loaded_Q_optical_time_and_frequency_qualified","window_DFT_half_max","linewidth_checks","relative_Q_pole_to_linewidth_residual")
            if k in p}
    bulkfile=folder/"ring-filed-bulk-registration.json"
    bulk=json.loads(bulkfile.read_bytes())
    bshift=bulk["meshes"][str(mesh)]["conditional_shift_nm"]
    cn=abs(remaining)-max(abs(remaining+s) for s in bshift)
    references=folder/"isolated-ring-vendor-references.json"
    tidyfile=folder/"v014-ring3d-tidy3d-r20-t4800-wall-tensor.json"
    tidy_bytes=historical_report_bytes(tidyfile)
    tidy=json.loads(tidy_bytes);tr=json.loads(references.read_bytes())["references"]["tidy3d"]
    tc=tr["loaded_ring"]["central_peak_um"]
    tlocal=min(tidy["qualified_peaks"],key=lambda s:abs(s["wavelength_um"]-tc))
    comparison=channel_comparison(fixed["s_vendor_planes"][-1],vendor,pmask,phmask)
    for j,channel in enumerate(CHANNELS):
        residual=abs(np.angle(fixed["s_vendor_planes"][-1,:,j]*vendor[:,j].conj()))
        comparison[channel]["absolute_phase_eligible_count"]=int(phmask[:,j].sum())
        comparison[channel]["absolute_phase_within_0p10_count"]=int(np.sum(phmask[:,j]&(residual<=.1)))
    stats={}
    timing_fields=("acquisition_id","device_kind","grid_shape","cells","steps","dt_seconds","spacing_um",
                   "simulated_time_fs","cuda_event_elapsed_seconds","synchronized_step_seconds",
                   "compile_seconds","kernel_active_seconds","stage_through_steps_seconds","setup_seconds")
    memory_path=data/"fresh-memory.json"
    memory=json.loads(memory_path.read_bytes())
    for role,entry in memory["roles"].items():
        pf=entry["performance"]
        stats[f"r{memory['baseline_mesh']}-memory-"+role]={k:pf[k] for k in timing_fields}
        stats[f"r{memory['baseline_mesh']}-memory-"+role].update(wall_s=pf["stage_through_steps_seconds"],wall_scope="native setup through final step")
    for role in ("bottom-reference","top-reference","plus-half"):
        m,raw=read(data,native_key(role));pf=m["native"]["performance"]
        telemetry=[json.loads(f.read_bytes()) for f in data.glob(native_key(role)+"-*.telemetry.json")]
        telemetry=[row for row in telemetry if row["returncode"]==0 and row["stage_sha256"]==digest(data/(native_key(role)+".json"))]
        if len(telemetry)!=1:raise ValueError("Daily telemetry is not matched uniquely to the actual completed stage.")
        tele=telemetry[0];measure=np.asarray(tele["samples"])
        if tele["fields"][:7]!=["wall_seconds","memory_used_MiB","memory_free_MiB","GPU_utilization_percent","board_power_W","temperature_C","SM_clock_MHz"]:
            raise ValueError("Unknown board sensor ordering.")
        stats[role]={k:pf[k] for k in timing_fields}
        stats[role].update(field_sha256=digest(raw),receipt_sha256=digest(data/(native_key(role)+".json")),
            wall_s=m["wall_s_through_field_export"],wall_scope="native through field export",worker_wall_s=tele["wall_s"],
            board_measurement_count=len(measure),peak_observed_board_memory_MiB=float(np.nanmax(measure[:,1])),
            peak_observed_temperature_C=float(np.nanmax(measure[:,5])),peak_observed_board_power_W=float(np.nanmax(measure[:,4])),
            native_modal_basis_sha256=m["basis_sha256"],frozen_launch_sha256=m["source_and_offsets_sha256"])
    spectrum=data/"z-registered-spectra.npz"
    np.savez_compressed(spectrum,wavelength_um=WAVES,channels=CHANNELS,native_s=row["s_native"],common_s=row["s_shared"],
        transported_s=fixed["s_vendor_planes"],vendor_s=vendor,native_power_mask=row["power_valid"],native_phase_mask=row["phase_valid"],
        commercial_fixed_power_mask=pmask,commercial_fixed_phase_mask=phmask,amplitude_floor=row["floor"])
    return dict(resolution=mesh,protocol_sha256=digest(protocol),prediction_sha256=digest(prereg),
        source_sha256=digest(Path(__file__)),geometry_sha256=digest(data/"certificate.json"),baseline_receipt_sha256=digest(base),
        vendor_source_sha256=digest(curve),project_source_sha256=digest(file),vertical_translation_um=delta,
        central=dict(original=before,new=center,published_um=target,published_power=vpeak["read_peak_power"],
            observed_shift_nm=movement,predicted_shift_interval_nm=[low,high],prediction_match=bool(low<=movement<=high),
            observed_minus_predicted_range_nm=[movement-high,movement-low],new_minus_published_nm=remaining,
            absolute_peak_error_reduction_nm=gain,practical_gain_pass=bool(before["qualified"] and center["qualified"] and gain>=.75)),
        all_three_peaks=new,new_FSR_nm=(np.diff([p["wavelength_um"] for p in new])*1000).tolist(),
        previous_FSR_nm=old["FSR_nm"],vendor_all_peaks=original["vendor_comparison"]["published_drop_resonances"],
        commercial_phase_scope=old["commercial_fixed_profile_check"]["note"],temporal_extension_trigger=temporal_failure(row),native_stability=row["stability"],
        fixed_mode_basis_qualified=basis_ok,fixed_basis_comparisons=overlaps,
        commercial_fixed_mode=comparison,
        previous_fixed_mode={ch:{k:line[k] for k in ("power_qualified_count","mean_abs_power_residual","rms_power_residual")}
                             for ch,line in old["commercial_fixed_profile_check"]["channels"].items()},
        baseline_filed_consequence=dict(source_sha256=digest(bulkfile),conditional_shift_nm=bshift,
            worst_case_improvement_nm=cn,conditional_gpu_followup=bool(mesh==24 and center["qualified"] and bulk["matched_resolvable"] and cn>=.75)),
        temporal_pole_check=dict(protocol_sha256=pole["pole_protocol_sha256"],native_analysis_sha256=digest(polepath),
            current=pole_summary(pole),baseline=pole_summary(oldp["cases"][tag]),
            native_commercial_power_linewidth=oldp["commercial_native"]),
        independent_Tidy3D_reference=dict(receipt_sha256=sha256(tidy_bytes).hexdigest(),source_url=tidy["source_url"],
            reference_manifest_sha256=digest(references),geometry=tr["add_drop_geometry"],published_central_nm=tc*1000,
            measured_central_nm=tlocal["wavelength_um"]*1000,central_difference_nm=1000*(tlocal["wavelength_um"]-tc),
            measured_central_power=tlocal["drop_power"],stable_bins=tidy["valid_bins"],total_bins=tidy["total_bins"],
            scope="Separate radius-5 um Si/oxide ring, original published digitized spectrum. No newly measured 3D FDTD or absolute vendor phase for this separate structure."),
        channel_order=list(CHANNELS),selected_bins=selected,native_timings=stats,
        fresh_memory=dict(receipt_sha256=digest(memory_path),required_MiB=memory["admission_required_mib"],
                          free_at_admission_MiB=memory["free_at_completion_mib"],actual_qualified=memory["admitted_at_measurement"]),
        field_acquisitions_cuda_seconds=sum(stats[k]["cuda_event_elapsed_seconds"] for k in ("bottom-reference","top-reference","plus-half")),
        capacity_probes_cuda_seconds=sum(stats[k]["cuda_event_elapsed_seconds"] for k in stats if "-memory-" in k),
        dense_local_spectra_sha256=digest(spectrum),native_spectral_grid_count=len(WAVES),
        interpretation="This controlled translation changes the registration of both material interfaces and buses. The workbench measures new fields on unchanged physical probe coordinates using recomputed matched launch and receiver modes. The separate Tidy3D benchmark has different geometry; no X/Y translation or vendor-fit parameter was inferred here.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("public",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.data,a.public),separators=(",",":"),allow_nan=False)+"\n")
