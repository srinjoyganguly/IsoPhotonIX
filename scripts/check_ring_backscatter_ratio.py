"""Test the affine inverse-ratio identity of a single coherently backscattered mode pair."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.loaded_ring_x_registration import ROOT, digest
from scripts.loaded_ring_x_spectra import WAVES


def characterize(wave, s, stable, floor, width, ch):
    center, fwhm = width["peak_um"], width["fwhm_nm"]/1000
    offset = (wave-center)/fwhm
    eligible = (stable[:,ch] & stable[:,2] &
                np.all(abs(s[:,:,ch])>floor[None,:,ch],axis=0) &
                np.all(abs(s[:,:,2])>floor[None,:,2],axis=0))
    anchor = []
    for bound in (-.45,+.45):
        choices = np.flatnonzero(eligible & (abs(offset-bound)<=.12))
        if not len(choices):
            return dict(qualified=False,reason="No joint stable bin near a registered anchor.",
                        eligible_near_line=int(np.sum(eligible & (abs(offset)<=1.5))))
        anchor.append(int(choices[np.argmin(abs(offset[choices]-bound))]))
    if len(set(anchor))!=2:raise ValueError("Two independent frequency anchors required.")
    mask = eligible & (abs(offset)<=1.5)
    mask[anchor] = False
    n = int(mask.sum()); inside = int(np.sum(mask&(abs(offset)<=.3)))
    outside = int(np.sum(mask&(abs(offset)>=.6)))
    covered = n>=9 and inside>=3 and outside>=3
    k = 2*np.pi*.299792458*(1/wave-1/center)
    rows = []
    for f in s:
        q = f[anchor,2]/f[anchor,ch]
        slope = (q[1]-q[0])/(k[anchor[1]]-k[anchor[0]])
        constant = q[0]-slope*k[anchor[0]]
        if not np.isfinite(slope) or slope==0:
            return dict(qualified=False,reason="Vanishing or nonfinite inverse-ratio slope.")
        pred = f[mask,2]/(constant+slope*k[mask])
        measured = f[mask,ch]
        dp = abs(abs(pred)**2-abs(measured)**2)
        phase = abs(np.angle(pred*measured.conj()))
        ok = (dp<=.02)&(phase<=.10)
        pole = -constant/slope
        nearest = np.flatnonzero(mask)
        def worst(x):
            return dict(value=float(np.max(x)),wavelength_um=float(wave[nearest[np.argmax(x)]])) if n else None
        rows.append(dict(within_joint_tolerances=int(ok.sum()),fraction_pass=float(ok.mean()) if n else 0.,
            maximum_absolute_power_residual=worst(dp),maximum_absolute_phase_residual_rad=worst(phase),
            per_bin_amplitude_prediction=[[float(wave[i]),float(p.real),float(p.imag)] for i,p in zip(nearest,pred)],
            affine_zero_omega_relative_to_peak_per_fs=[float(pole.real),float(pole.imag)],
            passive_sign=bool(pole.imag<0),conditional_inverse_slope_magnitude_per_fs=float(1/abs(slope))))
    return dict(qualified=bool(covered and all(r["fraction_pass"]>=.90 for r in rows)),
        anchors_wavelength_um=wave[anchor].tolist(),anchors_offsets_FWHM=offset[anchor].tolist(),
        upper_and_lower_anchor_margin_FWHM=.12,holdouts=n,within_0p3_FWHM=inside,
        outside_0p6_FWHM=outside,coverage_pass=covered,windows=rows,
        all_windows_passive_sign=all(r["passive_sign"] for r in rows))


def run(data, mesh):
    folder=ROOT/"docs/verification"
    rp=folder/("ring-vertical-device.json" if mesh==24 else "ring-vertical-r20-device.json")
    record=json.loads(rp.read_bytes())
    archive=data/"z-registered-spectra.npz"
    if digest(archive)!=record["dense_local_spectra_sha256"]:raise ValueError("Wrong native spectrum.")
    width=record["temporal_pole_check"]["current"]["window_DFT_half_max"][-1]
    if not width["eligible"]:raise ValueError("A measured central linewidth is required.")
    with np.load(archive,allow_pickle=False) as a:
        if not np.array_equal(a["wavelength_um"],WAVES):raise ValueError("Native wavelength axis differs.")
        rows={n:characterize(WAVES,a["common_s"],a["native_power_mask"]&a["native_phase_mask"],
                             a["amplitude_floor"],width,ch) for n,ch in (("reflection",0),("add_side",3))}
    return dict(protocol_sha256=digest(folder/"ring-backscatter-ratio-protocol.json"),source_sha256=digest(Path(__file__)),
        device_receipt_sha256=digest(rp),native_spectrum_sha256=digest(archive),mesh=mesh,
        common_planes_x_um=[-3.85,3.85,-3.85,3.85],central_wavelength_um=width["peak_um"],
        linewidth_nm=width["fwhm_nm"],channel_results=rows,
        scope="Conditional native port-level test of an isolated pair with constant coupling and negligible direct reverse path. The measured drop is the input to the held-out reverse-channel predictions. The zeros and inverse slopes are parameters of that ratio. They do not establish the intrinsic cavity poles, a physical scatterer or its location.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    p.add_argument("mesh",type=int,choices=(20,24));p.add_argument("output",type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.data,a.mesh),indent=2,allow_nan=False)+"\n")
