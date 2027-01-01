"""Compare measured smooth-section scattering, direct enclosing power and tangent-mode residuals."""
import argparse
import json
import subprocess
import hashlib
from pathlib import Path

import numpy as np

from scripts.loaded_ring_direction import WAVELENGTHS
from scripts.loaded_ring_direction_analysis import direction_result, modes, regions
from scripts.loaded_ring_x_registration import digest
from scripts.ring_smooth_control import PROTOCOL, ROOT, GENTLE, configuration


# The four gentle acquisitions have a single common, complete source manifest.
# Only evidence reduction may consult it. New GPU launches require the live files.
GENTLE_SNAPSHOT="1a6b93ac25bb94826b30dd20a7261cfaef0a41f2"
GENTLE_INPUTS="519021faf91648c3c82531a122501e8eff42db69942ffb41cbc0719a6408bb5c"


def verify_gentle_inputs(sources):
    raw=json.dumps(sources,sort_keys=True,separators=(",",":")).encode()
    if hashlib.sha256(raw).hexdigest()!=GENTLE_INPUTS:
        raise ValueError("Unexpected gentle-profile source manifest.")
    if all(digest(ROOT/name)==sha for name,sha in sources.items()):
        return
    for name,sha in sources.items():
        saved=subprocess.check_output(["git","show",GENTLE_SNAPSHOT+":"+name],cwd=ROOT)
        if hashlib.sha256(saved).hexdigest()!=sha:
            raise ValueError("Original gentle-profile source differs at "+name)


def native(data, case):
    mp=data/(case+".json")
    m=json.loads(mp.read_bytes())
    path=data/(case+".npz")
    res=json.loads((data/(case+"-resource.json")).read_bytes())
    if (m["config"]!=configuration(case) or m["arrays_sha256"]!=digest(path)
        or res["stage_sha256"]!=digest(mp) or m["performance"]["platform"]!="gpu"
        or not m["performance"]["cuda_event_elapsed_seconds"]>0):
        raise ValueError("Native stage integrity or timed NVIDIA placement failed for "+case)
    if case.endswith("gentle"):
        verify_gentle_inputs(m["sources"])
    else:
        verify_original_inputs(m["sources"])
    with np.load(path,allow_pickle=False) as stream:
        arrays=dict(stream)
    arrays["sides"]=m["config"]["observer_sides"]
    return m,arrays,res


def verify_original_inputs(sources):
    for name,value in sources.items():
        if digest(ROOT/name)==value:
            continue
        # The four first-stage acquisitions precede the second registered profile.
        saved=subprocess.check_output(["git","show","1db7ecb0fd5d945e23341f3d0b804f3f854fb6ef:"+name],cwd=ROOT)
        if hashlib.sha256(saved).hexdigest()!=value:
            raise ValueError("The original native source cannot be reconstructed from its registered commit.")


def fluxes(cfg, arrays):
    """Direct six-face integration. Each terminal line gets its own transverse footprint."""
    g=cfg["geometry"]
    straight=g["case"].startswith("straight")
    radius=g["radius_um"]
    dx=1/g["resolution"]
    all_faces=[]
    stray_faces=[]
    entering=None
    for j,face in enumerate(cfg["enclosure"]):
        axis=face["axis"]
        fields=arrays["box_"+str(j)]
        e1,e2,h1,h2=np.moveaxis(fields,2,0)
        flux=(e1*h2.conj()-e2*h1.conj()).real*(.5*face["sign"])
        a,b=[i for i in range(3) if i!=axis]
        def coordinates(i):
            return g["origin_um"][i]+dx*(face["start"][i]+np.arange(face["size"][i])+.5*(i==2))
        weights=np.full((face["size"][a],face["size"][b]),dx*dx)
        weights[[0,-1],:]*=.5
        weights[:,[0,-1]]*=.5
        all_faces.append(np.einsum("...ij,ij->...",flux,weights))
        off=np.ones_like(weights,dtype=bool)
        terminal=(straight and axis==1) or (not straight and j==0)
        if terminal:
            lateral=coordinates(a)[:,None]
            # Half-grid threshold represents the same node set despite roundoff at ±0.9.
            for center in ([radius] if straight else [-radius,radius]):
                aperture=np.broadcast_to(abs(lateral-center)<=.90+1e-10,off.shape)
                off &= ~aperture
                if face["sign"]==-1 and (straight or center<0):
                    entering=-np.einsum("...ij,ij->...",flux,weights*aperture)
        stray_faces.append(np.einsum("...ij,ij->...",flux,weights*off))
    if entering is None:
        raise ValueError("No incident electromagnetic aperture in the enclosure.")
    return np.stack(all_faces,axis=-1), np.stack(stray_faces,axis=-1),entering


def channels(m, a):
    c=modes(a,WAVELENGTHS)
    ports=m["config"]["ports"]
    direction=int(ports[0]["inward_sign"]<0)
    out=int(ports[1]["inward_sign"]>0)
    inc=c[:,:,0,direction]
    return inc,c[:,:,0,1-direction]/inc,c[:,:,1,out]/inc


def curved_control(data, arrays):
    feeds=[]
    for case in ("east-plus","east-minus"):
        meta=json.loads((data/(case+".json")).read_bytes())
        path=data/(case+".npz")
        if digest(path)!=meta["arrays_sha256"]:
            raise ValueError("Curved reference hash mismatch.")
        with np.load(path,allow_pickle=False) as s:
            feeds.append({"sides":["east"],"surface_EH_y":s["surface_EH_y"]})
    field=np.zeros(len(WAVELENGTHS))
    flux=np.zeros_like(field)
    for i in range(len(field)):
        for win in range(3):
            for crop in (0,4):
                measure=direction_result(regions(arrays,"east",crop,win,i),*[regions(f,"east",crop,win,i) for f in feeds])
                if not measure["usable"]:
                    raise ValueError("Unusable native curved-mode reference.")
                field[i]=max(field[i],measure["heldout_field_error"])
                flux[i]=max(flux[i],measure["relative_signed_flux_error"])
    return field,flux


def metrics(data, prior, family, gates, gentle_data=None):
    ref,a,res_a=native(data,family+"-ref")
    trial_data=gentle_data or data
    trial="gentle" if gentle_data is not None else "phase"
    dev,b,res_b=native(trial_data,family+"-"+trial)
    for key in ("source_material_hash","source_profile_hash","source_waveform","plane_material_hash","versions","device_name"):
        if ref[key]!=dev[key]:
            raise ValueError("Matched-control ports or source changed: "+key)
    inc,r,t=channels(ref,a)
    inc2,r2,t2=channels(dev,b)
    broad=modes(a,np.linspace(1.5,1.6,201))
    incident_ratio=abs(inc2/inc)
    phase=np.angle(t2/t)
    rel=t2/t
    box,off,pin=fluxes(ref["config"],a)
    box2,off2,_=fluxes(dev["config"],b)
    if not np.all(np.isfinite(pin)) or np.min(pin)<=0:
        raise ValueError("The incident aperture must have positive signed power.")
    leakage_change=(off2-off)/pin[...,None]
    drift=np.max(abs(rel[:,None]-rel[None,:]),axis=(0,1))
    phase_drift=np.max(abs(np.angle(rel[:,None]/rel[None,:])),axis=(0,1))
    values=dict(incident_fraction=np.min(abs(inc2)/np.max(abs(broad[:,:,0,0]),axis=1)[:,None],axis=0),
        incident_ratio_min=np.min(incident_ratio,axis=0),incident_ratio_max=np.max(incident_ratio,axis=0),
        reflection_amplitude_change=np.max(abs(r2-r),axis=0),through_power_change=np.max(abs(abs(t2)**2-abs(t)**2),axis=0),
        min_abs_phase_rad=np.min(abs(phase),axis=0),max_abs_phase_rad=np.max(abs(phase),axis=0),
        phase_window_change_rad=phase_drift,complex_transfer_window_change=drift,
        abs_excess_offguide=np.max(abs(np.sum(leakage_change,axis=-1)),axis=0),
        sum_abs_facewise_offguide=np.max(np.sum(abs(leakage_change),axis=-1),axis=0),
        box_balance=np.maximum(np.max(abs(np.sum(box,axis=-1)/pin),axis=0), np.max(abs(np.sum(box2,axis=-1)/pin),axis=0)))
    checks=dict(incident_resolved=values["incident_fraction"]>=gates["min_incident_fraction"],
        incident_balance=(values["incident_ratio_min"]>=gates["incident_device_reference_bounds"][0])&
                         (values["incident_ratio_max"]<=gates["incident_device_reference_bounds"][1]),
        added_reflection=values["reflection_amplitude_change"]<=gates["max_reflection_amplitude_change"],
        through_power=values["through_power_change"]<=gates["max_through_power_change"],
        changed_phase=(values["min_abs_phase_rad"]>=gates["absolute_phase_change_rad"][0])&
                      (values["max_abs_phase_rad"]<=gates["absolute_phase_change_rad"][1]),
        phase_settled=phase_drift<=gates["max_phase_window_change_rad"],
        amplitude_settled=drift<=gates["max_complex_transfer_window_change"],
        excess_offguide=values["abs_excess_offguide"]<=gates["max_abs_integrated_excess_offguide_per_incident"],
        facewise_offguide=values["sum_abs_facewise_offguide"]<=gates["max_sum_absolute_facewise_offguide_changes"],
        closed_box_balance=values["box_balance"]<=gates["max_abs_box_flux_balance"])
    if family=="bend":
        field,flux=curved_control(prior,b)
        values.update(tangent_field_residual=field,tangent_flux_residual=flux)
        checks.update(tangent_field=field<=gates["curved_remote_field_residual"],tangent_flux=flux<=gates["curved_remote_flux_residual"])
    else:
        stray=np.maximum(abs(off.sum(axis=-1)/pin),abs(off2.sum(axis=-1)/pin))
        values["total_offguide"]=np.max(stray,axis=0)
        checks["total_offguide"]=values["total_offguide"]<=gates["straight_max_abs_total_offguide"]
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("Nonfinite smooth control observable.")
    rows=[]
    for i,wavelength in enumerate(WAVELENGTHS):
        rows.append(dict(wavelength_um=float(wavelength),phase_rad=float(phase[-1,i]),
             reflected_reference_power=float(abs(r[-1,i])**2),reflected_device_power=float(abs(r2[-1,i])**2),
             through_reference_power=float(abs(t[-1,i])**2),through_device_power=float(abs(t2[-1,i])**2),
             signed_offguide_reference=float(off[-1,i].sum()/pin[-1,i]),
             signed_offguide_device=float(off2[-1,i].sum()/pin[-1,i]),
             checks={name:bool(v[i]) for name,v in checks.items()},limits_observed={name:float(v[i]) for name,v in values.items()}))
    timing={}
    for name,stage,resources in (("ref",ref,res_a),(trial,dev,res_b)):
        tm=stage["performance"]
        timing[name]={k:tm[k] for k in ("acquisition_id","device_kind","grid_shape","spacing_um","cells","dt_seconds","steps",
            "simulated_time_fs","compile_seconds","synchronized_step_seconds","cuda_event_elapsed_seconds","kernel_active_seconds")}
        timing[name].update(worker_wall_s=resources["worker_wall_s"],field_sha256=stage["arrays_sha256"],
                            full_timing_receipt_sha256=digest((data if name=="ref" else trial_data)/(family+"-"+name+".json")))
    return dict(qualified=all(v.all() for v in checks.values()),wavelengths=rows,timing=timing)


def evaluate(data, prior, gentle_data=None):
    protocol=json.loads((ROOT/PROTOCOL).read_bytes())
    result={f:metrics(data,prior,f,protocol["gates"],gentle_data) for f in ("straight","bend")}
    report=dict(schema="isophotonix-smooth-lower-ring-controls-v1",protocol_sha256=digest(ROOT/(GENTLE if gentle_data else PROTOCOL)),
                geometry_sha256=digest((gentle_data or data)/"geometry.json"),evaluation_sha256=digest(Path(__file__)),
                qualified=all(r["qualified"] for r in result.values()),families=result)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",required=True,type=Path)
    parser.add_argument("--prior",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--gentle-data",type=Path)
    args=parser.parse_args()
    result=evaluate(args.data,args.prior,args.gentle_data)
    text=json.dumps(result,separators=(",",":"),allow_nan=False)+"\n"
    if args.output.exists() and args.output.read_text()!=text:
        raise ValueError("Use a different file to preserve an existing measurement.")
    args.output.write_text(text)
    print({k:v["qualified"] for k,v in result["families"].items()})
