"""Reduce public native receipts into the compact shipped ring measurement catalog."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.dataset_catalog import required_report_bytes

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"docs/verification"
ROUTES=(("r20","20 cells/µm","ring-matched-wall-device.json"),
        ("r24","24 cells/µm","ring-matched-wall-r24-device.json"),
        ("r24-long","24 cells/µm · double duration","ring-r24-duration.json"))


def row(value):
    return dict(wavelength_nm=1000*value["wavelength_um"],drop_power=value["drop_power"],
                stable=value["qualified"],window_power_span=value["window_power_span"],
                window_position_span_nm=value["window_position_span_nm"])


def phase_mechanisms():
    paths=[BASE/name for name in ("ring-three-mesh-guide-shifts.json","ring-three-mesh-bend.json","ring-first-pass-arc.json.gz")]
    records={p:required_report_bytes(p) for p in paths}
    straight,bend,arc=[json.loads(gzip.decompress(data) if p.suffix==".gz" else data)
                       for p,data in records.items()]
    contrasts=[]
    for old,new in ((20,24),(24,28)):
        k=f"r{old}_to_r{new}"
        direct=arc["comparisons"][k]
        ideal=bend["pairs"][k]
        pulse=straight["pairs"][k][1]
        measured=direct["actual_central_shift_nm"]
        if abs(measured-ideal["measured_shift_nm"])>1e-8 or abs(measured-pulse["ring_shift_nm"])>1e-8:
            raise ValueError("The physical ring diagnostics used different measured central lines.")
        sample=[row["predicted_shift_nm"] for row in ideal["samples"]]
        contrasts.append(dict(mesh_pair=[old,new],observed_nm=measured,straight_nm=pulse["mean_reference_shift_nm"],
              ideal_bend_nm=[min(sample),max(sample)],first_pass_nm={v["arc"]:v["conditional_shift_range_nm"] for v in direct["arcs"]},
              quarter_difference_nm=direct["maximum_quarter_prediction_difference_nm"],uniform_cause=direct["uniform_arc_cause_identified"]))
    windows=[j["windows"] for j in arc["meshes"]]
    clipped=[sum(any(not p["packet_pass"] for p in w["probes"]) for w in rows) for rows in windows]
    total={len(w) for w in windows}
    if len(set(clipped))!=1 or len(total)!=1:raise ValueError("The paired mesh windows cannot share the same label.")
    return dict(contrasts=contrasts,window_count=total.pop(),clipped_window_count=clipped[0],edge_limit=.20,quarter_limit_nm=.30,
        peak_edge_fraction=max(max(q["left_edge_to_peak"],q["right_edge_to_peak"]) for r in windows for w in r for q in w["probes"]),
        source_sha256={p.name:hashlib.sha256(data).hexdigest() for p,data in records.items()})


def build():
    rows=[];tidy=published=None
    routes=ROUTES
    finer_name="ring-r28-device.json"
    if (BASE/finer_name).is_file():
        routes=(*routes,("r28","28 cells/µm · independent refinement",finer_name))
    for key,label,name in routes:
        path=BASE/name
        if not path.is_file():
            if key=="r24-long":continue
            raise FileNotFoundError(path)
        d=json.loads(path.read_bytes())
        commit=subprocess.check_output(["git","log","-1","--format=%H","--",str(path.relative_to(ROOT))],cwd=ROOT,text=True).strip()
        if len(commit)!=40:
            raise ValueError("Publish the immutable native receipt before building its local summary.")
        old=d["central"];pub=dict(wavelength_nm=1000*old["published_um"],drop_power=old["published_power"])
        if published and pub!=published:raise ValueError("Inconsistent public reference between native acquisitions.")
        published=pub
        peaks=[row(p) for p in d["all_three_peaks"]]
        absolute=d["commercial_fixed_mode"]
        if key=="r28":
            bands={ch:dict(eligible=v["phase"]["eligible"],within_0p10=v["phase"]["within_limit"]) for ch,v in absolute.items()}
            bins=d["selected"]
            power_key="common_power"
        else:
            bands={ch:dict(eligible=v["absolute_phase_eligible_count"],within_0p10=v["absolute_phase_within_0p10_count"])
                   for ch,v in absolute.items()}
            bins=d["selected_bins"]
            power_key="native_power"
        near=min(bins,key=lambda b:abs(1000*b["wavelength_um"]-pub["wavelength_nm"]))
        role=d["native_timings"]["plus-half"]
        new=d.get("duration_only_test",{})
        wall=d.get("matched_wall_comparison",{})
        gate=wall.get("r20_registered_structural_remedy_pass",wall.get("r24_registered_structural_remedy_pass",
                       new.get("original_structural_confirmation_pass")))
        if key!="r28" and not isinstance(gate,bool):raise ValueError("Missing original optical wall-remedy decision.")
        holdout=new.get("all_physical_time_checks_pass")
        timing={k:role[k] for k in ("acquisition_id","device_kind","cells","steps","grid_shape","simulated_time_fs","cuda_event_elapsed_seconds","compile_seconds")}
        rows.append(dict(id=key,label=label,mesh=d["resolution"],peaks=peaks,source_url="https://github.com/srinjoyganguly/IsoPhotonIX/blob/"+commit+"/docs/verification/"+name,
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),central_error_nm=peaks[1]["wavelength_nm"]-pub["wavelength_nm"],
            central_drop_error=peaks[1]["drop_power"]-pub["drop_power"],vendor_selected_bin_nm=near["wavelength_um"]*1000,
            vendor_selected_bin_native_power=near[power_key],commercial_phase=bands,structural_gate=gate,
            duration_holdout=holdout,clock=timing,field_and_two_references_cuda_seconds=sum(d["native_timings"][role]["cuda_event_elapsed_seconds"]
            for role in ("bottom-reference","top-reference","plus-half"))))
        if key=="r28":
            rows[-1]["independent_refinement"]=dict(
                local_r24_to_r28=d["r24_to_r28_local"]["passed"],
                extrapolation=d["all_three_meshes"]["registered_asymptotic_pass"],
                central_wavelength_change_nm=d["r24_to_r28_local"]["position_change_nm"],
                central_power_change=d["r24_to_r28_local"]["height_change"])
        reference=d["independent_Tidy3D_reference"]
        tidy={k:reference[k] for k in ("source_url","published_central_nm","measured_central_nm","central_difference_nm","stable_bins","total_bins")}
    return dict(schema=1,components="Finite-height bus-loaded add/drop ring",rows=rows,lumerical=published,tidy3d=tidy,phase_mechanisms=phase_mechanisms(),
        common_planes_x_um=[-3.85,3.85,-3.85,3.85],channel_order=["reflection","through","drop","add_side"],
        note="Lumerical and Tidy3D use distinct example geometries. The Tidy3D measurement is separate from the 100 nm-gap Ansys ring.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(build(),indent=2,allow_nan=False)+"\n")
