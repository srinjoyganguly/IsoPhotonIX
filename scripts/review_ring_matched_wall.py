"""Compare full original and structurally modified ring acquisitions at registered wavelengths."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.compare_vertical_ring_meshes import span
from scripts.loaded_ring_x_registration import ROOT,digest,key,read
from scripts.loaded_ring_x_spectra import CHANNELS
from scripts.review_vertical_ring import run as optical_receipt


def run(parent,data,public):
    v=ROOT/"docs/verification"
    cert=json.loads((data/"certificate.json").read_bytes())
    mesh=cert.get("mesh",24)
    if mesh not in (20,24):
        raise ValueError("The registered constitutive comparisons cover the 20 and 24 cell meshes.")
    old_path=v/("ring-vertical-r20-device.json" if mesh==20 else "ring-vertical-device.json")
    protocol=v/("ring-matched-wall-device-protocol.json" if mesh==20 else "ring-matched-wall-r24-confirmation-protocol.json")
    old=json.loads(old_path.read_bytes());new=optical_receipt(data,public,matched_wall=True)
    verified={}
    for role in ("bottom-reference","top-reference","plus-half"):
        a,pa=read(parent,key(mesh,role));b,pb=read(data,key(mesh,role))
        if a["config"]["geometry"]!=b["config"]["geometry"]:raise ValueError("Parent and candidate physical geometry differ.")
        if a["native"]["material_sha256"]!=b["native"]["material_sha256"]:raise ValueError("A parent dielectric diagonal changed.")
        launch=a["source_and_offsets_sha256"]==b["source_and_offsets_sha256"]
        basis=a["basis_sha256"]==b["basis_sha256"]
        verified[role]=dict(identical_source=launch,identical_basis=basis,parent_fields_sha256=digest(pa),
            candidate_fields_sha256=digest(pb),common_native_plane_x_um=b["native_port_planes_x_um"])
        if not launch or not basis:raise ValueError("New matched acquisition differs in modal basis or source.")
    plus=cert["cases"]["plus-half"]["0.5"]
    native=read(data,key(mesh,"plus-half"))[0]
    if native["native"]["reciprocal_operator"]["new_links_sha256"]!=plus["new_links_sha256"]:
        raise ValueError("The actual full-device operator does not match its certified links.")
    old_data=parent/"z-registered-spectra.npz";new_data=data/"z-registered-spectra.npz"
    if digest(old_data)!=old["dense_local_spectra_sha256"] or digest(new_data)!=new["dense_local_spectra_sha256"]:
        raise ValueError("Common-plane spectra fingerprint mismatch.")
    with np.load(old_data,allow_pickle=False) as a,np.load(new_data,allow_pickle=False) as b:
        w=a["wavelength_um"]
        if not np.array_equal(w,b["wavelength_um"]):raise ValueError("Different native frequency samples.")
        y,z=a["common_s"][-1],b["common_s"][-1]
        pw=a["native_power_mask"]&b["native_power_mask"]
        ph=a["native_phase_mask"]&b["native_phase_mask"]
        diff=abs(abs(z)**2-abs(y)**2);angle=abs(np.angle(z*y.conj()))
        per={k:dict(power_difference=span(pw[:,c],diff[:,c],.02),phase_difference=span(ph[:,c],angle[:,c],.1))
             for c,k in enumerate(CHANNELS)}
        profile={}
        for k,state,val,rec in (("parent",a,y,old),("candidate",b,z,new)):
            pk=rec["central"]["new"]
            j=int(np.flatnonzero(w==pk["wavelength_um"]).item());power=abs(val[j])**2
            profile[k]=dict(wavelength_um=pk["wavelength_um"],power_by_channel=power.tolist(),peak_qualified=pk["qualified"],
                peak_power_valid=state["native_power_mask"][j].tolist(),phase_valid=state["native_phase_mask"][j].tolist())
    old_peak=profile["parent"];new_peak=profile["candidate"]
    rel=[1-new_peak["power_by_channel"][i]/old_peak["power_by_channel"][i] for i in (0,3)]
    lam_error_change=abs(new["central"]["new_minus_published_nm"])-abs(old["central"]["new_minus_published_nm"])
    target=old["central"]["published_power"]
    height_change=abs(new_peak["power_by_channel"][2]-target)-abs(old_peak["power_by_channel"][2]-target)
    passed=bool(old_peak["peak_qualified"] and new_peak["peak_qualified"] and all(new_peak["peak_power_valid"]) and
                all(old_peak["peak_power_valid"]) and min(rel)>=.25 and lam_error_change<=.30 and height_change<=.02)
    new["matched_wall_comparison"]=dict(parent_receipt_sha256=digest(old_path),parent_spectra_sha256=digest(old_data),
        source_sha256=digest(Path(__file__)),protocol_sha256=digest(protocol),
        native_link_certificate=plus["operator"],source_and_basis_verification=verified,common_plane_x_um=[-3.85,3.85,-3.85,3.85],
        own_peak=profile,relative_reflection_and_add_power_reduction=rel,
        change_in_absolute_commercial_center_error_nm=lam_error_change,
        change_in_absolute_commercial_peak_drop_power_error=height_change,all_wavelength_comparison=per,
        **{f"r{mesh}_registered_structural_remedy_pass":passed},
        scope="Only the reciprocal off-diagonal constitutive links were revised. Spectral and power measurements remain at absolute wavelengths. A single mesh cannot qualify a two-mesh or commercial remedy.")
    new["interpretation"]=f"An independent full r{mesh} Maxwell-consistent curved-wall experiment at the same physical x/z registration as the parent. The central.original field remains the older zero-z registration for source compatibility. The matched_wall_comparison group alone evaluates the wall-only change."
    return new


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("parent",type=Path);p.add_argument("data",type=Path)
    p.add_argument("public",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(run(a.parent,a.data,a.public),separators=(",",":"),allow_nan=False)+"\n")
