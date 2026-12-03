"""Qualify open-device complex modal transfer and field identity on independent native meshes."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from backend.vector_eme import vector_network
from compare_vector_step_meep import observations, pair, port_mode, project


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage_reader(root,pol,aperture):
    def read(widths):
        folder=root/(pol+"-"+"-".join(str(w) for w in widths))
        record=json.loads((folder/"receipt.json").read_bytes());name=f"aperture-{aperture:g}.npz"
        if checksum(folder/name)!=record["artifacts"][name]:raise ValueError("Open-step field archive was changed.")
        with np.load(folder/name,allow_pickle=False) as a:
            data={key:a[key] for key in ("fields","y","z","weights","native_alpha","native_scattered_alpha",
                                           "native_net_flux","native_scattered_input_flux")}
            data["mpb_k_cycles_per_um"]=a["native_k_cycles_per_um"]
            data["port_x_um"]=a["x_um"]
        meta=dict(configuration={"source_sha256":record["configuration"]["sources"]["scripts/measure_open_vector_step_meep.py"]},
                  archive_sha256=record["artifacts"][name],cpu_wall_s=record["actual_cpu_wall_s"],
                  actual_steps=record["actual_steps"],mesh_cells=record["full_grid_cells"],epsilon_probe=record["bulk_epsilon"])
        return data,meta
    return read


def local_eme(folder):
    meta=json.loads((folder/"metadata.json").read_bytes());cfg=json.loads((folder/"config.json").read_bytes())
    if (meta["config"]!=cfg or cfg["pml_um"]!=.5 or meta["reference_planes_x_um"]!=[-20.,20.] or
        cfg["geometry"]["domain"]["y"]!=6. or cfg["geometry"]["domain"]["z"]!=6. or cfg["resolution"]!=24):
        raise ValueError("Stored open model has different dimensions, planes or absorption.")
    if checksum(folder/"implementation.zip")!=meta["implementation_snapshot"]["sha256"]:raise ValueError("Stored open EME source bytes changed.")
    with np.load(folder/"arrays.npz",allow_pickle=False) as a:
        e,h,beta,s=[a[k] for k in ("E","H","beta","S")]
    groups=[[dict(E=e[a,j],H=h[a,j],beta=beta[0,a,j],n_eff=beta[0,a,j]*1.55/(2*np.pi),dA=1/24**2) for j in range(3)] for a in range(2)]
    original=vector_network(groups,[20.,20.])["S"]
    error=float(np.max(abs(original-s[0])))
    if error>1e-10:raise ValueError("Original-plane complex EME matrix could not be reproduced.")
    for group in groups:
        for i,m in enumerate(group[:2]):
            n=m["E"].shape[1];y=(np.arange(n)-n/2+(i==0)/2)/24;z=(np.arange(n)-n/2+(i==1)/2)/24
            center=(abs(y[:,None])<=.1)&(abs(z[None,:])<=.06)
            gauge=np.exp(-1j*np.angle(m["E"][i+1][center].sum()))
            m["E"]=m["E"]*gauge;m["H"]=m["H"]*gauge
    matrices={L:vector_network(groups,[L,L])["S"] for L in (0.,1.,1.25)}
    return groups,matrices,dict(implementation_sha256=meta["implementation_snapshot"]["sha256"],
        fields_sha256=checksum(folder/"arrays.npz"),old_plane_error=error,native_status=meta["wavelengths"][0])


def overlaps(data,pol,group):
    measured=port_mode(data,pol,5.)
    y,z,w=data["y"],data["z"],data["weights"]
    yy,zz=np.meshgrid(y,z,indexing="ij");mask=(abs(yy)<=1)&(abs(zz)<=.6)
    points=np.stack([yy[mask],zz[mask]],axis=1);area=w[mask]**.5
    def normalized(v):
        q=(v*area).ravel()
        if np.linalg.norm(q)==0:raise ValueError("Empty aperture in transverse mode tracking.")
        return q/np.linalg.norm(q)
    inc_e,inc_h=[normalized(q[:,mask]) for q in (measured[:2],measured[2:])]
    n=group[0]["E"].shape[1];node=(np.arange(n)-n/2)/24;half=node+1/48
    out=[]
    for mode in group:
        ey,ez=mode["E"][1:];hy,hz=mode["H"][1:]
        interpolated=[RegularGridInterpolator(axes,v,bounds_error=True)(points) for axes,v in
                      (((half,node),ey),((node,half),ez),((node,half),hy),((half,node),hz))]
        e,h=normalized(np.array(interpolated[:2])),normalized(np.array(interpolated[2:]))
        out.append(float(abs((np.vdot(e,inc_e)+np.vdot(h,inc_h))/2)))
    return out


def run(raw,eme):
    groups,matrix,original=local_eme(eme);out=[];records=[]
    for folder in sorted(raw.iterdir()):
        if not (folder/"receipt.json").is_file():continue
        m=json.loads((folder/"receipt.json").read_bytes())
        records.append(dict(case=folder.name,actual_cpu_wall_s=m["actual_cpu_wall_s"],actual_steps=m["actual_steps"],full_grid_cells=m["full_grid_cells"],
            material_map_max_delta=max(m["matched_uniform_max_epsilon_delta"],default=0.),bulk_epsilon=m["bulk_epsilon"],native_times=m["physical_meep_time_um_c"],
            source_sha=m["configuration"]["sources"]["scripts/measure_open_vector_step_meep.py"],archive_files=m["artifacts"]))
    for mode,pol in enumerate(("TE","TM")):
        measured={};sources={};database={}
        for ap in (3.,4.,5.):
            read=stage_reader(raw,pol,ap);m=observations(raw,24,ap,pol,stage_reader=read)
            source={}
            for side,width in enumerate((500,460)):
                a,_=read([width,width]);f=a["native_net_flux"][-1,0];modes=a["native_alpha"][-1]
                scale=project(a["fields"],port_mode(a,pol,ap),a["weights"])[-1]
                powers=abs(modes[0])**2
                source[width]=dict(native_input_flux=float(f),native_fundamental_fraction=float((powers[0]-powers[1])/f),
                    unit_in=float(abs(modes[0,0]/scale[0,0])**2),unit_out=float(abs(modes[1,0]/scale[-1,0])**2),
                    input_mode_overlaps=overlaps(a,pol,groups[side]) if ap==5. else None)
            for direction,widths in enumerate(((500,460),(460,500))):
                d,_=read(widths);s=m["step"][direction];plane=s["planes"][0]
                power_units=source[widths[1]]["unit_out"]/source[widths[0]]["unit_in"]
                s["calibrated_t"]=pair(complex(*plane["t"])*np.sqrt(power_units))
                s["calibrated_T"]=float(plane["T"]*power_units)
                s["native_total_axial_transmission"]=float(d["native_net_flux"][-1,1]/source[widths[0]]["native_input_flux"])
                s["native_coherent_backwards_net_flux"]=float(-d["native_scattered_input_flux"][-1]/source[widths[0]]["native_input_flux"])
            measured[ap]=m;sources[ap]=source;database[ap]=dict(aperture_um=ap,native=m,straight_modes=source)
        comparisons=[]
        for direction,widths in enumerate(((500,460),(460,500))):
            col=mode+3*direction;row=mode+3*(1-direction);primary=measured[5.]["step"][direction];plane=primary["planes"][0]
            r,t=complex(*plane["r"]),complex(*plane["t"])
            er,et=matrix[1.25][col,col],matrix[1.25][row,col]
            delta={}
            for ap in (3.,4.):
                other=measured[ap]["step"][direction];q=other["planes"][0]
                delta[ap]=dict(complex_t=float(abs(t-complex(*q["t"]))),complex_r=float(abs(r-complex(*q["r"]))),
                        native_MPB_R_absolute=float(abs(primary["native_MPB_R"]-other["native_MPB_R"])),
                        native_net_output_power_ratio=float(other["native_total_axial_transmission"]/primary["native_total_axial_transmission"]))
            floor=max(primary["weak_r_repeatability_floor"],delta[4.]["complex_r"])
            identity={}
            for w in widths:
                values=sources[5.][w]["input_mode_overlaps"];others=[v for j,v in enumerate(values) if j!=mode]
                identity[w]=dict(overlaps=values,accepted=bool(values[mode]>=.95 and values[mode]-max(others)>=.05))
            gates=dict(identities=all(v["accepted"] for v in identity.values()),
                straight_through=all(abs(c["straight_T"]-1)<=.02 for c in measured[5.]["straight"]),
                straight_backward=all(c["backward_fraction_amplitude"]<=.02 for c in measured[5.]["straight"]),
                native_launch_fraction=all(sources[5.][w]["native_fundamental_fraction"]>=.98 for w in widths),
                late=max(plane["drift_t"],plane["drift_r"])<=.005,aperture=delta[4.]["complex_t"]<=.01,
                through_power=abs(abs(t)**2-abs(et)**2)<=.02,through_phase=abs(np.angle(t/et))<=.08,
                weak_r_resolved=abs(r)>3*floor,weak_r_abs=abs(r-er)<=.01,weak_r_relative=abs(abs(r)-abs(er))<=.25*abs(r))
            comparisons.append(dict(widths_nm=widths,EME_at_plane_r=pair(er),EME_at_plane_t=pair(et),Meep_at_plane_r=pair(r),Meep_at_plane_t=pair(t),
                EME_junction_r=pair(matrix[0.][col,col]),EME_junction_t=pair(matrix[0.][row,col]),Meep_junction_r=plane["r_local"],Meep_junction_t=plane["t_local"],
                EME_neff=[pair(group[mode]["n_eff"]) for group in groups],native_E_H_R=plane["R"],native_MPB_R=primary["native_MPB_R"],
                native_E_H_T=plane["T"],native_mpb_T=primary["native_MPB_T"],calibrated_T=primary["calibrated_T"],
                raw_port_phase_error_rad=float(abs(np.angle(t/et))),junction_phase_error_rad=float(abs(np.angle(complex(*plane["t_local"])/matrix[0.][row,col]))),
                aperture_changes=delta,weak_r_repeatability_floor=floor,mode_identity=identity,gates={k:bool(v) for k,v in gates.items()}))
        out.append(dict(polarization=pol,apertures=list(database.values()),comparisons=comparisons))
    if len(records)!=8:raise ValueError("The open benchmark requires eight completed raw runs.")
    return dict(native_records=records,EME=original,polarizations=out,open_mesh_count=1,
                third_channel="Withheld. The existing open EME junction continuity exceeds 29 percent for this input. No third-channel FDTD excitation was used.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("eme",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});a.output.write_text(json.dumps(run(a.raw,a.eme),separators=(",",":"),allow_nan=False)+"\n")
