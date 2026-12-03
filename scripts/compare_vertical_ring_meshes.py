"""Compare the two actual translated ring runs at identical wavelengths and physical port planes."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.loaded_ring_x_registration import ROOT,digest
from scripts.loaded_ring_x_spectra import CHANNELS,EXACT_ANSYS,MODE_WAVELENGTH,WAVES


def load(data,mesh,matched_wall=False):
    folder=ROOT/"docs/verification"
    path=folder/("ring-vertical-device.json" if mesh==24 else "ring-vertical-r20-device.json")
    if matched_wall:
        path=folder/("ring-matched-wall-r24-device.json" if mesh==24 else "ring-matched-wall-device.json")
    m=json.loads(path.read_bytes())
    archive=data/"z-registered-spectra.npz"
    if digest(archive)!=m["dense_local_spectra_sha256"]:raise ValueError("Preserved device spectrum differs from the recorded analysis.")
    with np.load(archive,allow_pickle=False) as a:
        grid=a["wavelength_um"]
        if not np.array_equal(grid,WAVES):raise ValueError("Matched native spectral samples required.")
        out={k:a[k] for k in ("common_s","native_phase_mask","native_power_mask","amplitude_floor")}
    return m,out,digest(path)


def span(mask,error,limit):
    sample=error[mask]
    return dict(eligible=int(mask.sum()),within_limit=int(np.sum(sample<=limit)),limit=limit,
        median=float(np.median(sample)) if len(sample) else None,
        rms=float(np.sqrt(np.mean(sample**2))) if len(sample) else None,
        p95=float(np.percentile(sample,95)) if len(sample) else None,maximum=float(max(sample)) if len(sample) else None)


def run(a20,a24,*,matched_wall=False):
    root=ROOT/"docs/verification"
    a,y,h20=load(a20,20,matched_wall);b,z,h24=load(a24,24,matched_wall)
    protocol=root/("ring-matched-wall-r24-confirmation-protocol.json" if matched_wall else "ring-vertical-r20-device-protocol.json")
    p,q=y["common_s"][-1],z["common_s"][-1]
    pw=y["native_power_mask"]&z["native_power_mask"]
    ph=y["native_phase_mask"]&z["native_phase_mask"]&(abs(p)>y["amplitude_floor"])&(abs(q)>z["amplitude_floor"])
    power=abs(abs(p)**2-abs(q)**2);phase=abs(np.angle(p*q.conjugate()))
    out={}
    for i,c in enumerate(CHANNELS):
        out[c]=dict(power=span(pw[:,i],power[:,i],.02),phase=span(ph[:,i],phase[:,i],.10),
            both_pass=int(np.sum(ph[:,i]&(power[:,i]<=.02)&(phase[:,i]<=.10))))
    central=[d["central"] for d in (a,b)]
    along_y=[v["new"] for v in central]
    wavelength=1000*(along_y[1]["wavelength_um"]-along_y[0]["wavelength_um"])
    height=along_y[1]["drop_power"]-along_y[0]["drop_power"]
    selected=[]
    for w in sorted({EXACT_ANSYS,MODE_WAVELENGTH,1.55,*(p["wavelength_um"] for p in along_y)}):
        i=int(np.argmin(abs(WAVES-w)))
        def complex_parts(row):return np.stack([row.real,row.imag],axis=-1).tolist()
        selected.append(dict(wavelength_um=float(WAVES[i]),r20_s=complex_parts(p[i]),r24_s=complex_parts(q[i]),
            eligible_power=pw[i].tolist(),eligible_phase=ph[i].tolist(),absolute_power_residual=power[i].tolist(),
            absolute_phase_residual_rad=[float(val) if valid else None for val,valid in zip(phase[i],ph[i])]))
    return dict(protocol_sha256=digest(protocol),source_sha256=digest(Path(__file__)),
        r20_receipt_sha256=h20,r24_receipt_sha256=h24,common_planes_um=[-3.85,3.85,-3.85,3.85],spectral_bins=len(WAVES),
        r20_z_shift_nm=25.,r24_z_shift_nm=1000*.5/24,r20_x_shift_nm=25.,r24_x_shift_nm=1000*.5/24,
        r20_central=central[0],r24_central=central[1],
        r24_minus_r20_registration_displacement_nm=central[1]["observed_shift_nm"]-central[0]["observed_shift_nm"],
        r24_minus_r20_shifted_peak_nm=wavelength,r24_minus_r20_shifted_drop_power=height,
        central_mesh_check=bool(all(v["qualified"] for v in along_y) and abs(wavelength)<=.3+1e-12 and abs(height)<=.02),
        channels=out,selected=selected,
        scope="Each raw power and complex transfer uses an independent matched two-bus reference and its measured propagation constant. All bins compare the same physical wavelength without line registration or fitted phase. Half-cell physical offsets, aperture rounding and PML rounding differ between the two full uniform meshes.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("r20",type=Path);p.add_argument("r24",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--matched-wall",action="store_true")
    a=p.parse_args();a.output.write_text(json.dumps(run(a.r20,a.r24,matched_wall=a.matched_wall),indent=2,allow_nan=False)+"\n")
