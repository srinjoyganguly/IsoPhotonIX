"""Identify phase discrepancies that survive exact cancellation of an input or constant port phase."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from scripts.loaded_ring_x_registration import ROOT,digest
from scripts.loaded_ring_x_spectra import CHANNELS,EXACT_ANSYS,MODE_WAVELENGTH,WAVES


def stats(x):
    return dict(median=float(np.median(x)),p95=float(np.percentile(x,95)),maximum=float(np.max(x))) if len(x) else None


def run(data,mesh):
    folder=ROOT/"docs/verification";receipt=folder/("ring-vertical-device.json" if mesh==24 else "ring-vertical-r20-device.json")
    registered=json.loads(receipt.read_bytes());src=data/"z-registered-spectra.npz"
    if digest(src)!=registered["dense_local_spectra_sha256"]:raise ValueError("Incorrect measured phase archive.")
    with np.load(src,allow_pickle=False) as d:
        w=d["wavelength_um"];u=d["transported_s"][-1];v=d["vendor_s"];mask=d["commercial_fixed_phase_mask"]
    if not np.array_equal(w,WAVES) or not registered["fixed_mode_basis_qualified"]:
        raise ValueError("The common fixed-mode basis or spectra do not qualify.")
    delta=u*v.conj();pairs={}
    for i,j in combinations(range(4),2):
        valid=mask[:,i]&mask[:,j]
        residual=np.angle(delta[:,i]*delta[:,j].conj())
        mag=abs(residual[valid])
        selected={}
        for nm in (MODE_WAVELENGTH,EXACT_ANSYS):
            k=np.flatnonzero(w==nm).item()
            selected[str(nm)]=float(residual[k]) if valid[k] else None
        pairs[CHANNELS[i]+"/"+CHANNELS[j]]=dict(jointly_eligible=int(valid.sum()),
            shared_phase_cannot_meet_both=int(np.sum(mag>.2)),pair_relative_phase_abs_rad=stats(mag),
            selected_signed_residual_rad=selected)
    regular=np.arange(15000,16001)/10000.
    loc=np.searchsorted(w,regular)
    if not np.array_equal(w[loc],regular):raise ValueError("Uniform wavelength anchors do not match.")
    out={}
    for ch,name in enumerate(CHANNELS):
        a,b=u[loc,ch],v[loc,ch];eligible=mask[loc,ch]
        theta=np.angle(a[1:]*a[:-1].conj());psi=np.angle(b[1:]*b[:-1].conj())
        delta_phase=[];delays=[];wavelengths=[]
        for ix in range(len(regular)-20):
            end=ix+20;sl=slice(ix,end)
            if not eligible[ix:end+1].all() or max(np.max(abs(theta[sl])),np.max(abs(psi[sl])))>=np.pi/2:continue
            phase=float(np.sum(theta[sl]-psi[sl]))
            dw=2*np.pi*.299792458*(1/regular[end]-1/regular[ix])
            delta_phase.append(phase);delays.append(phase/dw);wavelengths.append(regular[ix])
        delays=np.asarray(delays);delta_phase=np.asarray(delta_phase)
        out[name]=dict(eligible_2nm_segments=len(delays),within_0p10_rad=int(np.sum(abs(delta_phase)<=.1)),
            absolute_phase_advance_difference_rad=stats(abs(delta_phase)),absolute_group_delay_difference_fs=stats(abs(delays)),
            median_signed_group_delay_difference_fs=float(np.median(delays)) if len(delays) else None)
    return dict(protocol_sha256=digest(folder/"ring-phase-invariants-protocol.json"),source_sha256=digest(Path(__file__)),
        receipt_sha256=digest(receipt),spectra_sha256=digest(src),mesh=mesh,reference_x_um=[-4.2,4.2,-4.2,4.2],
        pairs=pairs,phase_advance=out,scope="Common input phase cancels algebraically for each pair. A failure above 0.20 rad proves that an arbitrary common rotation cannot meet 0.10 rad simultaneously in both channels. Phase advances compare contiguous eligible 2 nm bands and cancel constant port phases.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("mesh",type=int,choices=(20,24));p.add_argument("output",type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.data,a.mesh),indent=2,allow_nan=False)+"\n")
