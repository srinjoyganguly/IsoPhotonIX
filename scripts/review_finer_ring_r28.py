"""Test absolute spectral convergence of three independently sampled finite-height 3D ring meshes."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.compare_vertical_ring_meshes import span
from scripts.loaded_ring_x_registration import ROOT,archive,digest,key,read
from scripts.loaded_ring_x_spectra import CHANNELS,EXACT_ANSYS,WAVES,extract,native,peaks,straight
from scripts.phase_component_comparison import optical_sfile
from scripts.qualify_loaded_ring_x_registration import temporal_failure
from scripts.review_ring_azimuthal import performance


def refinement(wavelength_nm):
    u,v,w=wavelength_nm
    successive=[v-u,w-v]
    output=dict(wavelength_nm=list(wavelength_nm),successive_changes_nm=successive,monotonic_nonzero=False,
                apparent_order=None,extrapolated_wavelength_nm=None,remaining_fine_bias_nm=None,
                registered_asymptotic_pass=False)
    if successive[0]*successive[1]<=0:return output
    output["monotonic_nonzero"]=True
    ratio=successive[0]/successive[1]
    def predicted(p):
        return np.expm1(p*np.log(24/20)) / -np.expm1(p*np.log(24/28))
    if not predicted(.5)<=ratio<=predicted(4.):return output
    low,high=.5,4.
    for _ in range(56):
        middle=(low+high)/2
        if predicted(middle)<ratio:low=middle
        else:high=middle
    order=(low+high)/2
    missing=(w-v)/np.expm1(order*np.log(28/24))
    output.update(apparent_order=order,extrapolated_wavelength_nm=w+missing,remaining_fine_bias_nm=abs(missing),
                  registered_asymptotic_pass=bool(abs(missing)<=.30))
    return output


def comparison(a,b,power_mask,phase_mask):
    issues={}
    for i,ch in enumerate(CHANNELS):
        power=abs(abs(a[:,i])**2-abs(b[:,i])**2)
        phase=abs(np.angle(a[:,i]*b[:,i].conj()))
        issues[ch]=dict(power=span(power_mask[:,i],power,.02),phase=span(phase_mask[:,i],phase,.1))
    return issues


def run(r20,r24,data,public):
    from scripts.phase_ring_basis import central_overlaps,project_modes
    from scripts.review_vertical_ring import complex_pairs
    ev=ROOT/"docs/verification"
    ref20=ev/"ring-matched-wall-device.json";ref24=ev/"ring-matched-wall-r24-device.json"
    parents=[json.loads(p.read_bytes()) for p in (ref20,ref24)]
    cert=json.loads((data/"certificate.json").read_bytes())
    expected=ev/"ring-r28-independent-protocol.json"
    if cert["mesh"]!=28 or cert["protocol_sha256"]!=digest(expected):
        raise ValueError("Independent r28 geometry record does not match the registered protocol.")
    records=[native(data,28,r) for r in ("bottom-reference","top-reference","plus-half")]
    lo,hi,dev=records;m=dev["receipt"];g=m["config"]["geometry"]
    if (m["source_reference_id"]!=lo["receipt"]["native"]["performance"]["acquisition_id"] or
        m["basis_sha256"]!=lo["receipt"]["basis_sha256"] or m["source_and_offsets_sha256"]!=lo["receipt"]["source_and_offsets_sha256"] or
        m["native"]["reciprocal_operator"]["new_links_sha256"]!=cert["cases"]["plus-half"]["0.5"]["new_links_sha256"]):
        raise ValueError("Native r28 source, basis or 3D constitutive operator differs from the registered physical inputs.")
    for rec in records:
        row=rec["receipt"]
        if row["certificate_sha256"]!=digest(data/"certificate.json") or row["identity_errors"]:
            raise ValueError("Corrupt native stage identity.")
    spectroscopy=extract(dev,straight(lo),straight(hi))
    fixed=extract(dict(dev,signals=dev["fixed_signals"]),*[straight(dict(a,signals=a["fixed_signals"])) for a in (lo,hi)])
    pk=peaks(spectroscopy)
    center=pk[1]
    _,raw=read(data,key(28,"bottom-reference"))
    with np.load(raw,allow_pickle=False) as source:
        basis={"basis_wavelength_um":source.get("projection_wavelengths_um",np.array([1.49,1.52,1.55,1.58,1.61]))}
        for i in range(4):
            for q in "EH":basis[f"device_basis_{q}_{i}"]=source[f"basis_{q}_{i}"]
    fsp=public/"ansys-loaded-ring.fsp"
    dz=g["vertical_center_shift_cells"]/28
    registered=[(f,[xyz[0],xyz[1],xyz[2]+dz],eh) for f,xyz,eh in project_modes(fsp)]
    overlaps=central_overlaps(registered,g,basis)
    calibrated=all(v["overlap_magnitude"]>=.99 and abs(v["overlap_phase_rad"])<=.02 and v["native_aperture_to_full_filed_power"]>=.95 for v in overlaps)
    vendor_file=public/"ansys-four-port.txt"
    vendor,phase_file,inside=optical_sfile(vendor_file,"ring",WAVES)
    pm=inside[:,None]&fixed["power_valid"]
    ph=calibrated&phase_file&fixed["phase_valid"]
    filed=archive(24)[0]["vendor_comparison"]["published_drop_resonances"]
    target=filed[1]
    target_lam=target["read_peak_um"];target_height=target["read_peak_power"]
    transport=fixed["s_vendor_planes"][-1]
    commercial=comparison(transport,vendor,pm,ph)
    central_nm=[r["central"]["new"]["wavelength_um"]*1000 for r in parents]+[1000*center["wavelength_um"]]
    central_power=[r["central"]["new"]["drop_power"] for r in parents]+[center["drop_power"]]
    three=refinement(central_nm)
    if not all(r["central"]["new"]["qualified"] for r in parents) or not center["qualified"]:
        three["registered_asymptotic_pass"]=False
    cross={}
    for label,parent,archive_dir in zip(("r20","r24"),parents,(r20,r24)):
        ar=archive_dir/"z-registered-spectra.npz"
        if digest(ar)!=parent["dense_local_spectra_sha256"]:
            raise ValueError("Previous mesh spectrum does not match the signed receipt.")
        with np.load(ar,allow_pickle=False) as orig:
            if not np.array_equal(orig["wavelength_um"],WAVES):raise ValueError("Spectral samples differ.")
            left=orig["common_s"][-1];right=spectroscopy["s_shared"][-1]
            pvalid=orig["native_power_mask"]&spectroscopy["power_valid"]
            pphase=orig["native_phase_mask"]&spectroscopy["phase_valid"]&(abs(left)>orig["amplitude_floor"])&(abs(right)>spectroscopy["floor"])
            cross[label]=comparison(left,right,pvalid,pphase)
    selection=[]
    for w in sorted({EXACT_ANSYS,1.55,*[a["wavelength_um"] for a in pk]}):
        idx=int(np.argmin(abs(WAVES-w)))
        selection.append(dict(wavelength_um=float(WAVES[idx]),native_common_S=complex_pairs(spectroscopy["s_shared"][-1,idx]),
                              common_power=spectroscopy["power"][-1,idx].tolist(),native_power_valid=spectroscopy["power_valid"][idx].tolist(),
                              native_phase_valid=spectroscopy["phase_valid"][idx].tolist(),native_phase_floor=spectroscopy["floor"][idx].tolist(),
                              transported_S=complex_pairs(transport[idx]),filed_S=complex_pairs(vendor[idx]),
                              commercial_phase_valid=ph[idx].tolist(),commercial_power_valid=pm[idx].tolist()))
    dense=data/"z-registered-spectra.npz"
    np.savez_compressed(dense,wavelength_um=WAVES,channels=CHANNELS,common_s=spectroscopy["s_shared"],native_s=spectroscopy["s_native"],
                        transported_s=fixed["s_vendor_planes"],vendor_s=vendor,native_power_mask=spectroscopy["power_valid"],
                        native_phase_mask=spectroscopy["phase_valid"],amplitude_floor=spectroscopy["floor"])
    casepath=data/"pole-qa"/(key(28,"plus-half")+"-case.json")
    pole=json.loads(casepath.read_bytes())
    if pole["acquisition_id"]!=m["native"]["performance"]["acquisition_id"]:raise ValueError("Independent pole analysis differs.")
    timings=performance(data)
    amp_error=center["drop_power"]-target_height
    wavelength_error=(center["wavelength_um"]-target_lam)*1000
    return dict(resolution=28,protocol_sha256=digest(expected),source_sha256=digest(Path(__file__)),geometry_receipt_sha256=digest(data/"certificate.json"),
                material_certificate=cert,parent_receipt_sha256=[digest(ref20),digest(ref24)],all_three_peaks=pk,
                native_FSR_nm=(np.diff([a["wavelength_um"] for a in pk])*1000).tolist(),vendor_all_peaks=filed,
                central=dict(new=center,published_um=target_lam,published_power=target_height,new_minus_published_nm=wavelength_error,
                             peak_drop_residual=amp_error,commercial_central_position_and_height_pass=bool(center["qualified"] and abs(wavelength_error)<=.30 and abs(amp_error)<=.02)),
                r24_to_r28_local=dict(position_change_nm=central_nm[2]-central_nm[1],height_change=central_power[2]-central_power[1],
                                     passed=bool(center["qualified"] and parents[1]["central"]["new"]["qualified"] and abs(central_nm[2]-central_nm[1])<=.30+1e-10 and abs(central_power[2]-central_power[1])<=.02)),
                all_three_meshes=three,three_central_heights=central_power,common_plane_x_um=[-3.85,3.85,-3.85,3.85],
                native_planes_x_um=m["native_port_planes_x_um"],same_absolute_bins_vs_earlier_meshes=cross,
                fixed_basis_overlaps=overlaps,fixed_basis_qualified=calibrated,commercial_fixed_mode=commercial,selected=selection,
                vendor_mode_source_sha256=digest(fsp),vendor_s_source_sha256=digest(vendor_file),temporal_extension_trigger=temporal_failure(spectroscopy),
                native_stability=spectroscopy["stability"],independent_Tidy3D_reference=parents[1]["independent_Tidy3D_reference"],
                temporal_pole_check={k:pole[k] for k in ("acquisition_id","verified_single_temporal_pole","window_DFT_half_max","central_candidates","standalone_FWHM_qualified","loaded_Q_optical_time_and_frequency_qualified")},
                native_timings=timings,dense_local_spectra_sha256=digest(dense),spectral_bins=len(WAVES),
                scope="Independent 28-cell finite-height model. Every wavelength and complex phase uses its own two measured straight references and the registered physical planes. The three-mesh fit, local convergence, weak phases and commercial line comparison have independent outcomes.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for s in ("r20","r24","data","public","output"):p.add_argument(s,type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(run(a.r20,a.r24,a.data,a.public),indent=2,allow_nan=False)+"\n")
