"""Check extended r24 fields against their original signed time prefix and frozen physical gates."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.loaded_ring_x_registration import ROOT,digest,key,read
from scripts.review_vertical_ring import run as optical


def prefix(parent,new):
    before,w1=read(parent,key(24,"plus-half"))
    now,w2=read(new,key(24,"plus-half",2))
    identical=dict(material=before["native"]["material_sha256"]==now["native"]["material_sha256"],
                   links=before["native"]["reciprocal_operator"]["new_links_sha256"]==now["native"]["reciprocal_operator"]["new_links_sha256"],
                   launch=before["source_and_offsets_sha256"]==now["source_and_offsets_sha256"],
                   basis=before["basis_sha256"]==now["basis_sha256"],geometry=before["config"]["geometry"]==now["config"]["geometry"])
    series={}
    with np.load(w1,allow_pickle=False) as a,np.load(w2,allow_pickle=False) as b:
        n=len(a["time_um_c"])
        if len(b["time_um_c"])<=n:raise ValueError("The retest did not extend the recorded field duration.")
        identical["time_prefix"]=np.array_equal(a["time_um_c"],b["time_um_c"][:n])
        for name in ("projections","ring_Hz"):
            # Check each independently measured port/basis/direction or spatial probe waveform.
            old=a[name];current=b[name][:n]
            if old.shape!=current.shape:raise ValueError("Native observer configuration changed.")
            peak=np.max(abs(old),axis=0)
            err=np.max(abs(old-current),axis=0)
            ratio=np.divide(err,peak,out=np.full(peak.shape,np.inf),where=peak>0)
            ratio[(peak==0)&(err==0)]=0
            series[name]=dict(prefix_samples=n,identical_bytes=bool(np.array_equal(old,current)),
                              relative_max_per_series=ratio.tolist(),maximum_relative=float(np.max(ratio)))
    for r in ("bottom-reference","top-reference"):
        a,ar=read(parent,key(24,r));b,br=read(new,key(24,r))
        identical[r+"_new_matched_basis"]=a["basis_sha256"]==b["basis_sha256"]
        identical[r+"_new_matched_source"]=a["source_and_offsets_sha256"]==b["source_and_offsets_sha256"]
    passed=bool(all(identical.values()) and all(d["maximum_relative"]<=1e-5 for d in series.values()))
    return dict(invariants=identical,early_measured_waveform=series,prefix_identity_pass=passed,
                old_field_sha256=digest(w1),new_field_sha256=digest(w2),parent_acquisition_id=before["native"]["performance"]["acquisition_id"],
                extended_acquisition_id=now["native"]["performance"]["acquisition_id"])


def run(parent,data,public):
    ev=ROOT/"docs/verification"
    original=ev/"ring-matched-wall-r24-device.json"
    a=json.loads(original.read_bytes())
    b=optical(data,public,matched_wall=True,duration_scale=2)
    checked=prefix(parent,data)
    old=a["all_three_peaks"];new=b["all_three_peaks"]
    dlam=(new[1]["wavelength_um"]-old[1]["wavelength_um"])*1000
    dpeak=new[1]["drop_power"]-old[1]["drop_power"]
    peaks=all(v["qualified"] for v in new)
    passed=bool(checked["prefix_identity_pass"] and peaks and abs(dlam)<=.30+1e-10 and abs(dpeak)<=.02 and
                b["native_stability"]["usable_spectrum"] and not b["temporal_extension_trigger"])
    b["duration_only_test"]=dict(protocol_sha256=digest(ev/"ring-r24-duration-protocol.json"),analysis_sha256=digest(Path(__file__)),
                                 parent_optical_receipt_sha256=digest(original),identity=checked,
                                 original_three_peak_wavelength_nm=[v["wavelength_um"]*1000 for v in old],
                                 original_three_peak_window_power_span=[v["window_power_span"] for v in old],
                                 extended_three_peak_window_power_span=[v["window_power_span"] for v in new],
                                 central_shift_nm=dlam,central_drop_difference=dpeak,all_three_peaks_qualified=peaks,
                                 all_physical_time_checks_pass=passed,
                                 original_structural_confirmation_pass=a["matched_wall_comparison"]["r24_registered_structural_remedy_pass"])
    b["interpretation"]="A fresh two-duration propagation tests the unresolved blue power after verifying the entire original time-series prefix. The original structural r24 result is preserved independently."
    return b


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("parent","data","public","output"):p.add_argument(name,type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(run(a.parent,a.data,a.public),separators=(",",":"),allow_nan=False)+"\n")
