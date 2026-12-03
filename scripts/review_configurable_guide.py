"""Evaluate measured phase, signed powers, waveform reversal and physical boundary changes."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.loaded_ring_x_registration import ROOT,digest


def stage(data,role):
    metadata=data/role/"result.json";m=json.loads(metadata.read_bytes())
    cfg_path=data/(role+".json");cfg=json.loads(cfg_path.read_bytes());arr=data/role/"arrays.npz"
    if (digest(cfg_path)!=m["control_input_sha256"] or digest(arr)!=m["arrays_sha256"]
        or m["actual_device"]!="CPU" or m["solver"]!="meep"):
        raise ValueError("Native Meep stage, configuration or fields cannot be verified.")
    with np.load(arr,allow_pickle=False) as a:
        if not all(np.isfinite(a[k]).all() for k in ("fields","monitor_EH","modal_amplitudes")):
            raise ValueError("Nonfinite signed fields.")
    return cfg,m,arr


def launch(data,role):
    cfg,m,arr=stage(data,role)
    ports=m["monitor_ports"];source=cfg["experiment"]["sources"][0]
    band=source["band"]-1; branch=int(source["direction"]<0);marks=[];amps=[];indices=[];anchors=[]
    for p in ports:
        modes=p["modes"]
        b=modes[band]["branches"][branch]
        amp=complex(b["real"],b["imag"]);amps.append(amp);indices.append(b["neff"]);anchors.append(b["anchor_index"])
        incident=sum(mode["branches"][branch]["power"] for mode in modes)
        opposite=sum(mode["branches"][1-branch]["power"] for mode in modes)
        marks.append(dict(x_um=p["x_um"],dominant_selected_fraction=b["power"]/incident,
            opposite_fraction=opposite/incident,direct_EH_flux_relative_difference=abs(p["total_flux"]-p["collocated_field_flux"])/abs(p["total_flux"]),
            selected_modal_vs_total=(p["selected_signed_modal_flux"]-p["total_flux"])/abs(p["total_flux"]),
            native_signed_flux=p["total_flux"],direct_signed_flux=p["collocated_field_flux"]))
    ratio=amps[1]/amps[0];signed_beta=2*np.pi*np.mean(indices)/cfg["wavelength_um"]
    residual=float(np.angle(ratio*np.exp(-1j*signed_beta*(ports[1]["x_um"]-ports[0]["x_um"]))))
    gate=dict(dominant_selected_mode=min(q["dominant_selected_fraction"] for q in marks)>=.98,
        weak_reverse=max(q["opposite_fraction"] for q in marks)<=.01,transfer_power=abs(abs(ratio)**2-1)<=.03,
        transfer_phase=abs(residual)<=.15,same_gauge=len(set(anchors))==1,
        signed_flux=all(source["direction"]*q["native_signed_flux"]>0 and q["direct_EH_flux_relative_difference"]<=.08 for q in marks))
    return dict(input_sha256=m["control_input_sha256"],field_sha256=m["arrays_sha256"],steps=m["time_steps"],
        compute_s=m["timings"]["compute_s"],checks=gate,qualified=all(gate.values()),planes=marks,
        transfer=[float(ratio.real),float(ratio.imag)],phase_error_rad=residual,power_ratio=float(abs(ratio)**2))


def relnorm(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(a),np.linalg.norm(b),1e-100))


def review(data,refined):
    results={}
    roles=("band1","band1-short","band1-reverse","band2","band2-short","band2-reverse")
    for mesh,d in ((14,data),(16,refined)):
        cases={k:launch(d,k) for k in roles}
        times={};qualified=True
        for band in ("band1","band2"):
            a,b=(complex(*cases[k]["transfer"]) for k in (band,band+"-short"))
            times[band]=float(abs(a-b))
            qualified &= times[band]<=.03
        results[str(mesh)]=dict(launches=cases,finite_duration_complex_transfer_change=times,
            qualified=bool(qualified and all(v["qualified"] for v in cases.values())))
    _,plus,a=stage(data,"dipoles-plus");_,minus,b=stage(data,"dipoles-minus")
    with np.load(a) as ap,np.load(b) as am:
        reversed_field={k:relnorm(ap[k],-am[k]) for k in ("fields","monitor_EH","modal_amplitudes")}
    periodic=launch(data,"periodic-y");cfg,mp,path=stage(data,"periodic-y");_,_,fixed=stage(data,"band1")
    with np.load(path) as ap,np.load(fixed) as af:
        periodic_change=relnorm(ap["fields"],af["fields"])
    folder=ROOT/"docs"/"verification"
    return dict(protocols={k:digest(folder/k) for k in ("guide-multimode-protocol.json","guide-multimode-mesh-protocol.json")},
        sources={k:digest(ROOT/k) for k in ("backend/adapters/meep_guide_ports.py","backend/adapters/meep3d_adapter.py",
            "backend/guide_experiment.py","scripts/qualify_configurable_guide.py","scripts/review_configurable_guide.py")},
        meep=mp["versions"],resolutions=results,dipoles=dict(signed_residual=reversed_field,qualified=max(reversed_field.values())<=1e-6,
            plus_field_sha256=plus["arrays_sha256"],minus_field_sha256=minus["arrays_sha256"],controlled_sums=plus["monitor_ports"]),
        periodic_y=dict(launch=periodic,physical_field_change=periodic_change,verified=cfg["experiment"]["y_boundary"]=="periodic" and periodic_change>1e-6),
        scope="Two distinct guided MPB modes in one finite dielectric strip. Selected modal flux may differ from total flux. Higher bands, residual radiation and other user-configured designs require independent checks.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("r14",type=Path);p.add_argument("r16",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(review(a.r14,a.r16),separators=(",",":"),allow_nan=False)+"\n")
