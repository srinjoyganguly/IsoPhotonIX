"""Predict closed-ring smooth holdouts using only the unchanged old training launches."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from backend.dataset_catalog import required_report_bytes
from scripts.compare_loaded_ring3d import lumerical_spectrum
from scripts.loaded_ring_direction import SIDES, WAVELENGTHS
from scripts.loaded_ring_x_registration import ROOT,digest
from scripts.qualify_ring_smooth_control import native
from scripts.qualify_ring_upper_response import (CROPS,WINDOWS,STUDIES,compare,external,load_fields,
    matrices_at,observations_at,qualify_family,serial)


def run(data,prior,reference):
    directory=ROOT/"docs"/"verification"
    original_file=directory/"ring-upper-response.json"
    raw=required_report_bytes(original_file)
    original=json.loads(raw)
    cal_file=data/"control-result.json"
    if not json.loads(cal_file.read_bytes())["qualified"]:
        raise ValueError("Independent fixture calibration failed.")
    refs,live,_,_,_,refmax,_=load_fields(prior,ROOT/"datasets"/"loaded-ring-direction",
        ROOT/"datasets"/"loaded-ring-x-registration",directory/"ring-upper-response-geometry.json")
    geometry=json.loads((data/"geometry.json").read_bytes())["cases"]
    keys=("surface_component","surface_grid_indices","surface_grid_sizes","surface_sample_dt_um_c","surface_time_cut_indices",
          "surface_wavelength_um","surface_window_fraction","surface_x_um","surface_y_um","surface_z_um","time_um_c")
    receipts={}
    for family,train in STUDIES.items():
        case=family+"-gentle"
        m,a,res=native(data,case)
        base,b=live[train[0]]
        for k in ("source_material_hash","source_profile_hash","source_waveform","versions","device_name","plane_material_hash"):
            if m[k]!=base[k]:
                raise ValueError(f"The phase section changed the reference {k}.")
        for k in keys:
            if not np.array_equal(a[k],b[k]):
                raise ValueError(f"The physical plane or native field sampling differs for {k}.")
        if tuple(a["sides"])!=tuple(SIDES) or not np.isfinite(a["surface_EH_y"]).all():
            raise ValueError("Invalid tangent fields.")
        if geometry[case]["base_sha256"]!=base["material_sha256"] or geometry[case]["material_sha256"]!=m["material_sha256"]:
            raise ValueError("The upper-section baseline or held-out material changed.")
        # Keep the prior routine's lookup key for its held-out THIRD column only.
        live[train[2]]=m,a
        perf=m["performance"]
        receipts[case]={k:perf[k] for k in ("acquisition_id","device_kind","steps","cells","grid_shape","spacing_um",
            "dt_seconds","simulated_time_fs","cuda_event_elapsed_seconds","compile_seconds","synchronized_step_seconds","kernel_active_seconds")}
        receipts[case].update(stage_sha256=digest(data/(case+".json")),field_sha256=m["arrays_sha256"],worker_wall_s=res["worker_wall_s"])
    ext=external(live,refmax)
    vendor_wave,_,vendor_drop,provenance=lumerical_spectrum(reference)
    rows=[]; details={}
    for k,wavelength in enumerate(WAVELENGTHS):
        points={}
        for crop in CROPS:
            for win in WINDOWS:
                samples,cross=observations_at(k,crop,win,live,refs,ext)
                point=dict(samples=samples,g_cross=cross)
                for family,train in STUDIES.items():
                    point[family]={key:matrices_at(train,samples,cross,method) for key,method in
                        (("power_form","flux_coefficients"),("positive_joint","positive_coefficients"))}
                points[crop,win]=point
        families={family:qualify_family(family,points,ext,k) for family in STUDIES}
        original_obs=original["observations"][k]
        if abs(original_obs["wavelength_nm"]-wavelength*1000)>1e-9:
            raise ValueError("Original observation wavelengths changed.")
        for family,fit in families.items():
            before=original_obs["families"][family]
            if "U" in fit and not np.allclose(serial(fit["U"]),before["U"],rtol=1e-11,atol=1e-12):
                raise ValueError("The untouched training columns changed the inferred upper matrix.")
        comparison=compare(families)
        details[str(wavelength)]=dict(points=points,held_out=families,comparison=comparison)
        response={}
        for family,fit in families.items():
            l,_,h=STUDIES[family]
            e0=ext[l][2];e1=ext[h][2]
            observed="upper_left" if family=="dual" else "lower_right"
            p0=e0[observed][-1,k];p1=e1[observed][-1,k]
            ph=float(np.angle(p1*p0.conjugate())) if min(abs(p0),abs(p1))>.02 else None
            response[family]=dict(gates=fit["gates"],qualified=fit["qualified"],minimum_holdout_sine=fit.get("minimum_holdout_sine"),
                maximum_complex_holdout_error=fit.get("empirical_amplitude_bounds",{}).get("max_heldout_error"),
                maximum_power_holdout_error=fit.get("max_holdout_power_error"),observed_port=observed,unmodified_outgoing_power=abs(p0)**2,
                modified_outgoing_power=abs(p1)**2,modified_minus_unmodified_phase_rad=ph)
        rows.append(dict(wavelength_nm=1000*wavelength,families=response,upper_comparison_eligible=comparison["qualified"],
            three_times_empirical_amplitude_floor=comparison.get("three_times_floor"),coherent_return=comparison.get("by_side"),
            vendor_original_drop_power=float(np.interp(wavelength,vendor_wave,vendor_drop))))
    full=data/"gentle-upper-all-fits.json"
    full.write_text(json.dumps(serial(details),allow_nan=False,separators=(",",":"))+"\n")
    return dict(original_network_sha256=sha256(raw).hexdigest(),local_all_fits_sha256=digest(full),calibration_sha256=digest(cal_file),
        source_sha256=digest(Path(__file__)),geometry_sha256=digest(data/"geometry.json"),reference_sha256=provenance["attachment_sha256"],
        native_timings=receipts,wavelengths=rows,scope="The original unchanged dual-bus drop is comparable with the public power. Modified phase-section powers and phases are sensitivity controls. No published matched complex internal tangent fields are available. The bare case has no upper bus; the through-port sensitivity is shown there.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",required=True,type=Path)
    p.add_argument("--prior",required=True,type=Path);p.add_argument("--reference",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(serial(run(a.data,a.prior,a.reference)),separators=(",",":"),allow_nan=False)+"\n")
