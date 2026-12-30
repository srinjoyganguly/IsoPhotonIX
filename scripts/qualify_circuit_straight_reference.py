"""Compare a two-coupler mask to actual same-mesh straight transfers at the original pins."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PROOFS=ROOT/"docs/verification"
LAUNCHES=("left_upper","right_upper")
MESHES=(16,20)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pairs(z):
    return [float(z.real),float(z.imag)]


def read(path):
    return json.loads(path.read_bytes())


def cuda_reference(folder, name, mesh):
    raw=folder/(name+"-reference.npz")
    receipt=read(raw.with_suffix(".json"))
    config=read(folder/"run.json")
    ports=config["model"]["ports"]
    column=next(i for i,p in enumerate(ports) if p["name"]==name)
    p=ports[column]
    if (receipt["archive_sha256"]!=digest(raw) or receipt["field_device"]!="cuda:0"
        or not receipt["settled"] or config["resolution"]!=mesh
        or receipt["monitor_names"]!=[name,"straight_through"]):
        raise ValueError("The straight CUDA reference must match its original native measurement.")
    x=p["x"]
    nx=receipt["performance"]["grid_shape"][0]
    ix=round(mesh*x+nx/2)
    places=[(ix-nx/2)/mesh,(nx-ix-nx/2)/mesh]
    direction=0 if p["inward_sign"]==1 else 1
    with np.load(raw,allow_pickle=False) as z:
        modes=z["amplitudes"]
        through=modes[1,:,direction]/modes[0,:,direction]
        # Native final-window change bounds each complex amplitude by this absolute amount.
        error=receipt["history"][-1]["amplitude_change"]*np.max(abs(modes))
        bounds=np.sum(np.arcsin(np.minimum(1.,error/abs(modes[:,:,direction]))),axis=0)
        f=z["frequency_per_um"].copy()
    with np.load(folder/"arrays.npz",allow_pickle=False) as z:
        if not np.allclose(through,z["reference_through"][:,column],atol=1e-12,rtol=1e-12):
            raise ValueError("Raw CUDA directional extraction differs from original acquisition.")
    return dict(raw_sha256=digest(raw),stage_sha256=digest(raw.with_suffix(".json")),
                direction=p["inward_sign"],frequency=f,places=places,through=through,late=bounds)


def meep_reference(folder, name, mesh, cut):
    stem=folder/f"r{mesh}-{name}"
    info=read(stem.with_suffix(".json"));raw=stem.with_suffix(".npz")
    if info["array_sha256"]!=digest(raw) or not info["stage"]["settled"]:
        raise ValueError("The independent straight Meep acquisition must be settled and unchanged.")
    with np.load(raw,allow_pickle=False) as z:
        first,late=z["first"],z["late"]
        H=late[1]/late[0]
        f=z["frequency_per_um"].copy()
        places=z["pin_x_um"].tolist()
        repeat=abs(abs(first[0]/z["original_incident"])**2-1)
        late_delta=np.angle(H/(first[1]/first[0]))
    travelled=next(row for row in cut["stages"] if row["mesh"]==mesh and row["launch"]==name)
    index=np.asarray([v["late_Ey_index"] for v in travelled["channels"]])
    prediction=np.angle(H*np.exp(-2j*np.pi*f*index*abs(places[0]-places[1])))
    return dict(raw_sha256=digest(raw),stage_sha256=digest(stem.with_suffix(".json")),
                places=places,frequency=f,through=H,late=late_delta,incident_power_error=repeat,
                spatial_prediction_error=prediction,steps=info["total_steps"],wall_seconds=info["wall_seconds"])


def assess(lead_record,new_meep,coarse_cuda,fine_cuda):
    from backend.hierarchy_gpu_evidence import FINE, cut_bytes
    data=cut_bytes(ROOT,FINE)
    physical,cut=json.loads(data),read(lead_record)
    refs,reference_rows={},[]
    for mesh,cuda_dir in zip(MESHES,(coarse_cuda,fine_cuda),strict=True):
        for name in LAUNCHES:
            cuda=cuda_reference(cuda_dir,name,mesh)
            native=meep_reference(new_meep,name,mesh,cut)
            if native["places"]!=cuda["places"] or not np.allclose(native["frequency"],cuda["frequency"],atol=1e-14,rtol=0):
                raise ValueError("Two solvers have different physical pin planes or wavelength grids.")
            for i,f in enumerate(native["frequency"]):
                wave=float(1/f)
                ramp=native["spatial_prediction_error"][i]
                good=(abs(ramp)<=.02 and native["incident_power_error"][i]<=.002 and
                      all(abs(v["late"][i])<=.002 and abs(abs(v["through"][i])**2-1)<=.02 for v in (native,cuda)))
                refs[(mesh,name,round(wave,12))]=(native["through"][i],cuda["through"][i],bool(good))
                reference_rows.append(dict(mesh=mesh,launch=name,wavelength_um=wave,planes_um=native["places"],
                    meep_H=pairs(native["through"][i]),fdtdx_H=pairs(cuda["through"][i]),
                    meep_power=float(abs(native["through"][i])**2),fdtdx_power=float(abs(cuda["through"][i])**2),
                    measured_meep_late_delta_rad=float(native["late"][i]),cuda_late_bound_rad=float(cuda["late"][i]),
                    meep_repeat_incident_power_error=float(native["incident_power_error"][i]),
                    meep_direct_field_extrapolation_error_rad=float(ramp),meep_steps=native["steps"],
                    meep_wall_seconds=native["wall_seconds"],meep_sha256=native["raw_sha256"],
                    fdtdx_sha256=cuda["raw_sha256"],reference_pass=bool(good)))
    rows=[]
    for r in physical["samples"]:
        incoming,outgoing=r["incoming"],r["outgoing"]
        if incoming not in LAUNCHES or incoming.split("_")[0]==outgoing.split("_")[0]:continue
        phases={}; field={}
        wave=r["wavelength_um"]; eligible=True
        for mesh,tag in [(16,"_r16"),(20,"")]:
            M,G,qualified=refs[(mesh,incoming,round(wave,12))]
            Sm=complex(*r["meep_serial"+tag]);Sg=complex(*r["fdtdx"+tag])
            eligible &= qualified and min(abs(Sm)**2,abs(Sg)**2)>.02
            for engine,S,H in (("meep",Sm,M),("fdtdx",Sg,G)):
                key=engine+str(mesh)
                phases[key]=(S,S/H)
                field[key]=dict(signed_device=pairs(S),straight_referenced_phase_rad=float(np.angle(S/H)))
        comparisons={}
        for key,a,b in (("meep_mesh","meep20","meep16"),("fdtdx_mesh","fdtdx20","fdtdx16"),
                        ("cross_engine_16","fdtdx16","meep16"),("cross_engine_20","fdtdx20","meep20")):
            delta,excess=[float(np.angle(phases[a][i]/phases[b][i])) for i in (0,1)]
            comparisons[key]=dict(raw_delta_rad=delta,straight_referenced_delta_rad=excess,
                                  eligible=bool(eligible),passes=bool(abs(excess)<=.12) if eligible else None)
        rows.append(dict(incoming=incoming,outgoing=outgoing,wavelength_um=wave,amplitudes=field,comparisons=comparisons))
    if len(rows)!=12:raise ValueError("Missing one of the registered two-launch transferred channels.")
    summary={key:dict(eligible=sum(r["comparisons"][key]["eligible"] for r in rows),
                      passing=sum(r["comparisons"][key]["passes"] is True for r in rows),
                      maximum_rad=max(abs(r["comparisons"][key]["straight_referenced_delta_rad"]) for r in rows))
             for key in rows[0]["comparisons"]}
    return dict(schema="isophotonix-straight-referenced-circuit-v1",protocol_sha256=digest(PROOFS/"hierarchy-straight-referenced-protocol.json"),
                original_four_port_sha256=hashlib.sha256(data).hexdigest(),travelling_phase_sha256=digest(lead_record),
                phase_tolerance_rad=.12,straight_references=reference_rows,ports=rows,summary=summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("lead_record","meep","cuda16","cuda20","output"):parser.add_argument(key,type=Path)
    a=parser.parse_args();answer=assess(a.lead_record,a.meep,a.cuda16,a.cuda20)
    with a.output.open("x") as handle:json.dump(answer,handle,indent=2,allow_nan=False);handle.write("\n")
    print(json.dumps(answer["summary"]))
