"""Conditional cavity phase budget from the measured neighboring poles and fixed lead controls."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from scripts.compare_loaded_ring3d import lumerical_spectrum
from scripts.loaded_ring_x_registration import ROOT, digest
from scripts.loaded_ring_x_spectra import INTERVALS

PUBLIC_COMMIT="8ecd616d66708f1648ddde8626545b02729bbd2e"


def phase_slopes(waves,radius):
    frequency=299792.458/np.array(waves)  # GHz, wavelengths in micrometres
    fsr=-np.diff(frequency)
    if len(fsr)!=2 or fsr.min()<=0:
        raise ValueError("Three ordered, adjacent peaks are required.")
    return [dict(FSR_GHz=float(df),delay_fs=float(1e6/df),
                 loaded_group_index=float(299792.458/(df*2*np.pi*radius))) for df in fsr]


def run(reference):
    d=ROOT/"docs"/"verification"
    registration=json.loads((d/"loaded-ring-x-registration.json").read_bytes())
    source=json.loads((d/"v013-ring-project-audit.json").read_bytes())
    mode=json.loads((d/"ring-filed-mode.json").read_bytes())
    r=source["geometry"]["radius_um"]
    circ=2*np.pi*r
    grid,_,drop,origin=lumerical_spectrum(reference)
    published=[]; widths=[]
    for lo,hi in INTERVALS:
        mask=np.flatnonzero((grid>lo)&(grid<hi))
        i=mask[np.argmax(drop[mask])]
        if i in (mask[0],mask[-1]): raise ValueError("Reference peak on interval boundary.")
        published.append(float(grid[i]))
        widths.append(float((grid[i+1]-grid[i-1])*250))
    cases={"vendor":dict(peaks_um=published,peak_sampling_halfwidth_nm=widths,slopes=phase_slopes(published,r))}
    for name,row in registration["cases"].items():
        peaks=row["native_peaks"]
        waves=[v["wavelength_um"] for v in peaks]
        cases[name]=dict(peaks_um=waves,qualified=[v["qualified"] for v in peaks],slopes=phase_slopes(waves,r))
    local="r24-plus-half-t1"
    central=cases[local]["peaks_um"][1]; commercial=published[1]
    delta_f=299792.458*(1/central-1/commercial)
    delta_lambda=1000*(commercial-central)
    possible_bin_shift=widths[1]+.05
    def predict(dn):
        return {k:[float(1000*commercial*dn/x["loaded_group_index"]) for x in cases[k]["slopes"]]
                for k in (local,"vendor")}
    shifts={}
    def add(name,dn): shifts[name]=dict(delta_n=float(dn),linear_peak_shift_nm=predict(dn))
    nleads={k:v["mode"]["neff"] for k,v in mode["schemes"].items()}
    add("native_minus_nominal_area_same_filed_bulk",nleads["native_port"]-nleads["nominal_area_filed_bulk"])
    add("filed_bulk_minus_fixed_bulk_same_area",nleads["nominal_area_filed_bulk"]-nleads["nominal_area_fixed_bulk"])
    add("native_minus_fixed_area_same_grid",nleads["native_port"]-nleads["nominal_area_fixed_bulk"])
    add("cubic_centerline_length_minus_circle_equivalent_index",nleads["native_port"]*
        source["geometry"]["perimeter_difference_nm"]/(circ*1000))
    inputs={p:digest(d/p) for p in ("v013-ring-project-audit.json","loaded-ring-x-registration.json","ring-filed-mode.json")}
    for solver in ("tidy3d","mpb"):
        name=f"docs/verification/v013-ring-ports-{solver}.json"
        raw=subprocess.check_output(["git","show",PUBLIC_COMMIT+":"+name],cwd=ROOT)
        data=json.loads(raw)
        inputs[PUBLIC_COMMIT+":"+name]=hashlib.sha256(raw).hexdigest()
        if data["source_project_sha256"]!=mode["project_sha256"]:raise ValueError("Archived mode source mismatch")
        idx={row["material"]:row["neff"] for row in data["rows"]
             if row["resolution"]==128 and abs(row["wavelength_um"]-mode["wave_um"])<1e-12}
        add(solver+"_r128_filed_material_minus_fixed",idx["palik-table"]-idx["constant"])
        add(solver+"_filed_native_minus_r128_filed_bulk",nleads["native_port"]-idx["palik-table"])
    budget={}
    for k in (local,"vendor"):
        requested_phase=[2*np.pi*delta_f/x["FSR_GHz"] for x in cases[k]["slopes"]]
        budget[k]=dict(positive_extra_phase_rad=[float(v) for v in requested_phase],
            required_distributed_delta_n=[float(phi*commercial/(2*np.pi*circ)) for phi in requested_phase])
    return dict(provenance=inputs,source_spectrum_sha256=origin["attachment_sha256"],source_sha256=digest(Path(__file__)),
        radius_um=r,circumference_um=float(circ),central_target_minus_local_nm=delta_lambda,
        worst_case_half_bin_sampling_nm=possible_bin_shift,central_local_minus_vendor_GHz=float(delta_f),peaks=cases,
        required_phase_budget=budget,conditional_contributions=shifts,
        limits="Finite-difference delays include bus and bend phase. The local short-wavelength neighbor at r24 has unresolved peak power across time windows, so its spacing is descriptive. Half-bin sum is a sampling scale under a locally smooth isolated peak, not a full uncertainty bound. Straight-lead values cannot be assigned as the curved mode, and correlated terms may not be added. Ansys archives have no common originating run identifier.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",required=True,type=Path);parser.add_argument("--output",required=True,type=Path)
    a=parser.parse_args();a.output.write_text(json.dumps(run(a.reference),indent=2,allow_nan=False)+"\n")
