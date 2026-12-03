"""Compare measured two-band field propagation with independently solved MPB eigenspaces."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/"docs/verification/guide-sheet-two-band-protocol.json"


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def combined(e,h):
    """Normalize E and H separately to compare units while preserving their relative complex phase."""
    e=e[1:].ravel();h=h[1:].ravel()
    return np.concatenate((e/np.linalg.norm(e),h/np.linalg.norm(h)))/np.sqrt(2.)


def identity(data,r):
    independent=data/f"mpb-certified-r{r}"
    published=json.loads((independent/"modes.json").read_bytes())
    baseline=data/f"r{r}-b1-positive"
    met=json.loads((baseline/"metadata.json").read_bytes())
    rows=[]
    with np.load(baseline/"arrays.npz") as ref,np.load(independent/"fields.npz") as mpb:
        if not np.allclose(mpb["y_um"],ref["monitor_plane_y_um"],rtol=0,atol=1e-12) or not np.allclose(mpb["z_um"],ref["monitor_plane_z_um"],rtol=0,atol=1e-12):
            raise ValueError("Independent E/H fields were evaluated on different physical coordinates.")
        for i in range(2):
            parity=1 if i==0 else -1
            fields=combined(ref["receiver_mode_e"][i],ref["receiver_mode_h"][i])
            eligible=[]
            for row in published["bands"]:
                if (row["ey_transverse_fraction"]>=.5 and row["y_parity"]*parity>=.8 and row["signed_forward_flux"]>0
                    and row["group_velocity_over_c"]>0 and row["frequency_residual"]<=1e-7):
                    b=row["native_band"]
                    overlap=float(abs(np.vdot(combined(mpb[f"e{b}"],mpb[f"h{b}"]),fields)))
                    eligible.append((overlap,row))
            if len(eligible)!=1:raise ValueError("MPB field parity, flux and polarization did not identify a unique candidate among its four bands.")
            overlap,p=eligible[0];fd=met["modal_basis"]["bands"][i]
            delta=float(ref["receiver_neff"][i]-p["neff"])
            rows.append(dict(studio_band=i+1,measured_parity_family=fd["transverse_Ey_family"],
                 mpb_native_band=p["native_band"],mpb_neff=p["neff"],fdtdx_neff=float(ref["receiver_neff"][i]),
                 signed_index_difference=delta,full_transverse_eh_overlap=overlap,fdtdx_y_parity=fd["signed_y_parity"],
                 fdtdx_other_band_overlap=fd["other_band_normalized_overlap"],mpb_y_parity=p["y_parity"],
                 mpb_signed_flux=p["signed_forward_flux"],mpb_group_velocity_over_c=p["group_velocity_over_c"],
                 mpb_eigenfrequency_residual=p["frequency_residual"],mpb_transverse_ey_fraction=p["ey_transverse_fraction"],
                 qualified=bool(abs(delta)<=.04 and overlap>=.9)))
    return dict(mpb_receipt_sha256=sha(independent/"modes.json"),mpb_native_fields_sha256=sha(independent/"fields.npz"),
              full_vector_bands=published["bands"],core_center_yz_um=published["core_center_yz_um"],
              native_mpb_version=published["meep_version"],compared_modes=rows)


def load_case(data,name):
    p=data/name
    met=json.loads((p/"metadata.json").read_bytes())
    cfg=json.loads((p/"config.json").read_bytes())
    timing=met["performance"]
    if (met["actual_device"]!="cpu:0" or timing["platform"]!="cpu" or cfg["device"]!="cpu"
        or timing["synchronized_step_seconds"]<=0):
        raise ValueError("The explicit native CPU acquisition was not verified.")
    return p,met,dict(timing=timing,field_sha256=sha(p/"arrays.npz"),configuration_sha256=sha(p/"config.json"),
                source=met["source"],target=met["actual_device"])


def review(data):
    meshes={};runs={}
    for r in (18,20):
        reference=identity(data,r);cases=[]
        for i,mode in enumerate(reference["compared_modes"]):
            energies=[]
            for direction in ("positive","negative"):
                signed=1 if direction=="positive" else -1
                name=f"r{r}-b{i+1}-{direction}"
                p,met,run=load_case(data,name);runs[name]=run
                if (met["source"]["mode_band"]!=i+1 or signed*met["source"]["mode_signed_power"]<=0 or
                    abs(met["source"]["actual_mode_neff"]-mode["fdtdx_neff"])>1e-5):
                    raise ValueError("Measured native source, propagation sign and receive modes must match.")
                with np.load(p/"arrays.npz") as a:
                    alphas=a["modal_amplitudes"]
                    if alphas.shape!=(4,2,2) or not np.isfinite(alphas).all():raise ValueError("Incomplete measured directional fields.")
                    indices=[2,3] if signed==1 else [1,0]
                    d=0 if signed==1 else 1
                    forward=alphas[indices,:,d];opposing=alphas[indices,:,1-d]
                    own=forward[:,i];power=abs(own)**2
                    purity=power/np.sum(abs(forward)**2,axis=1)
                    ratio=power/np.maximum(abs(opposing[:,i])**2,np.finfo(float).tiny)
                    spacing=abs(np.diff(a["monitor_x_um"][indices])[0])
                    expected=2*np.pi*mode["mpb_neff"]*spacing/1.55
                    phase=float(np.angle(own[1]/own[0]*np.exp(-1j*expected)))
                    energies.append(power)
                    cases.append(dict(band=i+1,x_direction=signed,downstream_x_um=a["monitor_x_um"][indices].tolist(),
                        measured_power=power.tolist(),within_two_mode_power_fraction=purity.tolist(),
                        downstream_forward_to_reverse_power=ratio.tolist(),native_mode_spacing_um=float(spacing),
                        signed_propagation_phase_error_against_mpb_rad=phase,
                        passed=bool(np.min(purity)>=.90 and np.min(ratio)>=10 and abs(phase)<=.15)))
            mirror=abs(energies[0]-energies[1])/np.maximum(energies[0],energies[1])
            mode["opposing_launch_power_relative_differences"]=mirror.tolist()
            mode["mirror_power_pass"]=bool(np.max(mirror)<=.10)
        meshes[str(r)]=dict(reference=reference,launches=cases,
                            pass_all=all(v["passed"] for v in cases) and all(v["qualified"] and v["mirror_power_pass"] for v in reference["compared_modes"]))
    p,_,runs["r18-b2-minus-half"]=load_case(data,"r18-b2-minus-half")
    with np.load(p/"arrays.npz") as half,np.load(data/"r18-b2-positive/arrays.npz") as positive:
        expected=-.5*positive["modal_amplitudes"];scale=float(np.linalg.norm(half["modal_amplitudes"]-expected)/np.linalg.norm(expected))
    p,_,runs["r18-b1-unobserved"]=load_case(data,"r18-b1-unobserved")
    with np.load(p/"arrays.npz") as empty,np.load(data/"r18-b1-positive/arrays.npz") as full:
        unchanged={k:bool(np.array_equal(empty[k],full[k])) for k in empty.files}
    unique=len({v["timing"]["acquisition_id"] for v in runs.values()})
    return dict(protocol_sha256=sha(PROTOCOL),method_sha256=sha(Path(__file__)),meshes=meshes,
              native_runs=runs,distinct_physical_count=unique,amplitude_negative_half_relative_l2=scale,
              observers_preserved_all_native_baseline_arrays=unchanged,
              all_registered_optical_checks_pass=bool(all(m["pass_all"] for m in meshes.values()) and scale<=1e-5 and all(unchanged.values()) and unique==10),
              scope="Two selected guided mode powers in a centered, lossless wide dielectric guide. Purity is relative to the two selected guided modes. Residual signed section flux and full fields are available; absolute scattering requires a matched incident run.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();out=review(a.data);a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    if not out["all_registered_optical_checks_pass"]:raise SystemExit("Not all registered modal gates passed.")
