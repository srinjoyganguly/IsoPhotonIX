"""Test a broad direct-reflection explanation using matched native central and off-resonant fields."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.loaded_ring_x_registration import ROOT,digest,key
from scripts.loaded_ring_x_spectra import WAVES,EXACT_ANSYS,extract,native,straight
from scripts.phase_component_comparison import optical_sfile


def case(data,mesh,width,public):
    refs=[native(data,mesh,s) for s in ("bottom-reference","top-reference")]
    bottom,top=[straight(s) for s in refs]
    device=native(data,mesh,"plus-half");row=extract(device,bottom,top)
    thickness=width["fwhm_nm"]/1000
    if not width["eligible"] or thickness<=0:raise ValueError("No directly measured linewidth.")
    center=width["peak_um"];offset=(WAVES-center)/thickness
    windows={"peak":abs(offset)<=.5,"blue":(offset>=-5)&(offset<=-3),"red":(offset>=3)&(offset<=5)}
    S=row["s_shared"][-1];out={}
    for channel,name in ((0,"reflection"),(3,"add_side")):
        amp=abs(S[:,channel]);noise=row["floor"][:,channel]
        stats={}
        for k,w in windows.items():
            mask=w&row["power_valid"][:,channel]
            n=int(mask.sum())
            stats[k]=dict(samples=n,amplitude_min=float(amp[mask].min()) if n else None,
                amplitude_median=float(np.median(amp[mask])) if n else None,amplitude_max=float(amp[mask].max()) if n else None,
                median_lower_envelope=float(np.median(np.maximum(0,amp[mask]-noise[mask]))) if n else None,
                max_upper_envelope=float(np.max(amp[mask]+noise[mask])) if n else None)
        okay=stats["peak"]["samples"]>=5 and min(stats[s]["samples"] for s in ("blue","red"))>=10
        gain=stats["peak"]["median_lower_envelope"]-max(stats[s]["max_upper_envelope"] for s in ("blue","red")) if okay else None
        out[name]=dict(windows=stats,minimum_peak_over_shoulder_margin=gain,resonant_excess=bool(okay and gain>0))
    mask=windows["peak"]&row["phase_valid"][:,0]&row["phase_valid"][:,3]
    ratio=S[mask,3]/S[mask,0]
    phase0=float(np.angle(np.sum(ratio/abs(ratio)))) if len(ratio) else None
    pairing=dict(joint_phase_samples=int(len(ratio)),magnitude_min=float(min(abs(ratio))) if len(ratio) else None,
        magnitude_max=float(max(abs(ratio))) if len(ratio) else None,magnitude_median=float(np.median(abs(ratio))) if len(ratio) else None,
        circular_mean_phase_rad=phase0,phase_max_deviation_rad=float(np.max(abs(np.angle(ratio*np.exp(-1j*phase0))))) if len(ratio) else None)
    vendor,_,_=optical_sfile(public/"ansys-four-port.txt","ring",WAVES)
    sample={}
    for k,w in (("native_central",center),("published_central",EXACT_ANSYS)):
        i=int(np.argmin(abs(WAVES-w)));p=row["power"][-1,i];v=abs(vendor[i])**2
        sample[k]=dict(wavelength_um=float(WAVES[i]),native=p.tolist(),commercial=v.tolist(),native_sum=float(p.sum()),
            commercial_sum=float(v.sum()),native_unobserved_fraction=float(1-p.sum()),commercial_unobserved_fraction=float(1-v.sum()),
            native_background_straight_reflection_amplitudes=[float(abs(vv["reflection"][-1,i])) for vv in (bottom,top)],
            native_amplitude_floor=row["floor"][i].tolist(),phase_qualified=row["phase_valid"][i].tolist())
    return dict(native_sha256=device["receipt"]["arrays_sha256"],wavelength_um=center,FWHM_nm=width["fwhm_nm"],
                measured=out,paired_common_plane_outputs=pairing,power_accounting=sample)


def run(original,translated,mesh,public):
    v=ROOT/"docs/verification"
    base=json.loads((v/"loaded-ring-poles.json").read_bytes())["cases"][key(mesh,"plus-half")]["window_DFT_half_max"][-1]
    report="ring-vertical-device.json" if mesh==24 else "ring-vertical-r20-device.json"
    src=v/report;new=json.loads(src.read_bytes())["temporal_pole_check"]["current"]["window_DFT_half_max"][-1]
    return dict(protocol_sha256=digest(v/"ring-counterchannel-spectrum-protocol.json"),source_sha256=digest(Path(__file__)),
        loaded_receipt_sha256=digest(src),mesh=mesh,common_planes_um=[-3.85,3.85,-3.85,3.85],
        channel_order=["reflection","through","drop","add_side"],original=case(original,mesh,base,public),
        translated=case(translated,mesh,new,public),interpretation="The empirical envelopes contain the measured straight-port background and finite-window uncertainty. A pair of elevated counterpropagating outputs can originate from different physical scatterers fed by the same cavity. Their relative phase at fixed planes is measurable where both clear their local floor.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("original",type=Path);p.add_argument("translated",type=Path)
    p.add_argument("mesh",choices=(20,24),type=int);p.add_argument("public",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.original,a.translated,a.mesh,a.public),indent=2,allow_nan=False)+"\n")
