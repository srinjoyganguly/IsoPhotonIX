"""Predict finite turn-on power bias from MPB group delay and test actual late native phasors."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.review_sheet_two_band import ROOT,sha

PROTOCOL=ROOT/"docs/verification/guide-sheet-final-cycles-protocol.json"
CASES=(("r18-b1-positive",10),("r18-b2-positive",10),("r18-b2-negative",10),
       ("r20-b2-positive",10),("r18-b2-positive",8))


def prepare(data):
    for name,cycles in CASES:
        cfg=json.loads((data/name/"config.json").read_bytes())
        cfg["sheet_window_cycles"]=cycles
        from backend.study3d import Waveguide3DConfig
        doc=Waveguide3DConfig.model_validate(cfg).model_dump(by_alias=True)
        directory=data/(name+f"-final{cycles}");directory.mkdir(exist_ok=True)
        file=directory/"config.json";payload=json.dumps(doc,indent=2)+"\n"
        if file.exists() and file.read_text()!=payload:raise ValueError("Conflicting registered final-cycle geometry.")
        file.write_text(payload)


def group_reference(data,r,band):
    study=json.loads((data/f"mpb-certified-r{r}/modes.json").read_bytes())
    rows=[b for b in study["bands"] if b["ey_transverse_fraction"]>=.5 and (-1)**(band-1)*b["y_parity"]>=.8 and b["frequency_residual"]<=1e-7]
    if len(rows)!=1:raise ValueError("Missing independent field-identified group velocity.")
    return rows[0]


def power(data,name):
    p=data/name;cfg=json.loads((p/"config.json").read_bytes());met=json.loads((p/"metadata.json").read_bytes())
    timing=met["performance"]
    if timing["platform"]!=cfg["device"] or timing["steps"]<=0 or timing["synchronized_step_seconds"]<=0:
        raise ValueError("Native device or clock differs from the registered source.")
    direction=cfg["sheet_source"]["direction"];band=cfg["sheet_source"]["mode_band"]
    d=0 if direction=="+" else 1;ix=[2,3] if d==0 else [1,0]
    mode=group_reference(data,cfg["resolution"],band)
    with np.load(p/"arrays.npz") as raw:
        x=raw["monitor_x_um"][ix];a=raw["modal_amplitudes"][ix];s=a[:,band-1,d]
        powr=abs(s)**2;purity=powr/np.sum(abs(a[:,:,d])**2,axis=1)
        opposite=powr/np.maximum(abs(a[:,band-1,1-d])**2,np.finfo(float).tiny)
        spacing=abs(x[1]-x[0]);phase=float(np.angle(s[1]/s[0]*np.exp(-2j*np.pi*mode["neff"]*spacing/cfg["wavelength_um"])))
        native_config=met["source"];t=timing["simulated_time_fs"];v=mode["group_velocity_over_c"]*.299792458
        turn=4*cfg["wavelength_um"]/.299792458
        delayed=t-abs(x-native_config["x_um"])/v
        if min(delayed)<=turn:raise ValueError("Analytic fully arrived linear envelope is outside its domain.")
        predicted=float(((delayed[1]-turn/2)/(delayed[0]-turn/2))**2)
        interval=None
        if "sheet_window_cycles" in cfg:
            w=met["modal_time_window"];steps=raw["modal_sample_step"];fs=raw["modal_sample_time_fs"]
            actual=int(timing["steps"]);dt=timing["dt_seconds"]
            coherent=abs(w["actual_cycles"]-cfg["sheet_window_cycles"])<=.5*dt/(cfg["wavelength_um"]*1e-6/299792458.)+1e-10
            validated=(np.array_equal(steps,np.arange(w["first_step"],actual)) and w["stop_step_exclusive"]==actual and
                len(steps)==w["samples"] and np.array_equal(fs,steps*dt*1e15) and coherent and
                w["first_sample_fs"]>max(abs(x-native_config["x_um"])/v)+turn)
            interval=dict(**w,independently_checked=bool(validated))
        return dict(mode_band=band,direction=direction,source_x_um=native_config["x_um"],actual_x_um=x.tolist(),native_power=powr.tolist(),
            ratio=float(powr[1]/powr[0]),native_fraction=purity.tolist(),forward_over_reverse=opposite.tolist(),phase_error_rad=phase,
            mpb_group_velocity_over_c=mode["group_velocity_over_c"],mpb_beta_per_um=2*np.pi*mode["neff"]/cfg["wavelength_um"],
            predicted_full_window_ratio=predicted,wavelength_um=cfg["wavelength_um"],native_mode_neff=raw["receiver_neff"].tolist(),
            drive_turn_on_fs=turn,native_clock=timing,window=interval,field_sha256=sha(p/"arrays.npz"))


def review(data):
    whole={};late={};checks={}
    for r in (18,20):
        for b in (1,2):
            for side in ("positive","negative"):
                name=f"r{r}-b{b}-{side}";row=power(data,name)
                row["absolute_prediction_error"]=abs(row["ratio"]-row["predicted_full_window_ratio"])
                checks[name+"-prediction"]=row["absolute_prediction_error"]<=.03
                whole[name]=row
    for name,cycles in CASES:
        root=name+f"-final{cycles}";row=power(data,root);original=whole[name]
        with np.load(data/name/"arrays.npz") as baseline,np.load(data/root/"arrays.npz") as measured:
            same={k:bool(np.array_equal(measured[k],baseline[k])) for k in ("raw_epsilon","raw_fields","fields","receiver_mode_e","receiver_mode_h","receiver_neff")}
        full_error=abs(original["ratio"]-1.);end_error=abs(row["ratio"]-1.)
        row.update(unchanged_native_arrays=same,whole_to_late_bias_reduction=full_error/max(end_error,np.finfo(float).tiny))
        checks[root]=bool(row["window"]["independently_checked"] and all(same.values()) and end_error<=.025
            and end_error<=full_error/4 and min(row["native_fraction"])>=.90 and min(row["forward_over_reverse"])>=10 and abs(row["phase_error_rad"])<=.15)
        late[root]=row
    a,b=late["r18-b2-positive-final8"],late["r18-b2-positive-final10"]
    hold_error=np.abs(np.asarray(a["native_power"])/np.asarray(b["native_power"])-1)
    phase=float(abs(np.angle(np.exp(1j*(a["phase_error_rad"]-b["phase_error_rad"])))))
    checks["eight_vs_ten_cycles"]=bool(max(hold_error)<=.02 and phase<=.05)
    return dict(protocol_sha256=sha(PROTOCOL),method_sha256=sha(Path(__file__)),whole_window=whole,late_window=late,
        independent_8_vs_10_relative_power=hold_error.tolist(),independent_8_vs_10_phase_rad=phase,gates=checks,
        all_optical_checks_pass=all(checks.values()),scope="Finite-lossless straight guide; late phasor plateau compared with a no-fit signed source-arrival prediction. Device scattering and power loss require separate physical controls.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("prepare","review"));p.add_argument("data",type=Path)
    p.add_argument("output",type=Path,nargs="?");a=p.parse_args()
    if a.action=="prepare":prepare(a.data)
    else:
        if not a.output:p.error("A measured review requires an output.")
        j=review(a.data);a.output.write_text(json.dumps(j,indent=2,allow_nan=False)+"\n")
        if not j["all_optical_checks_pass"]:raise SystemExit("An optical final-cycle or independent prediction gate remains open.")
