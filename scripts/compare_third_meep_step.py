"""Evaluate true bilateral 3D Meep third-channel measurements in fixed physical EME port gauges."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_third_meep_straight import anchored_basis
from check_third_meep_source import digest,external
from compare_open_vector_step import local_eme,stage_reader
from compare_vector_step_meep import observations,project
from measure_open_vector_step_meep import APERTURES,verified


def evaluate(raw,eme,reference_folder,refinement,matched):
    survey=json.loads(refinement.read_bytes())
    if not survey["eligible_bilateral_settings"]:
        raise ValueError("There is no independently admitted native source pair.")
    choice=survey["eligible_bilateral_settings"][0]
    records=[]
    for widths in ((500,500),(460,460),(500,460),(460,500)):
        path=raw/("THIRD-"+"-".join(map(str,widths)))
        m=verified(path);cfg=m["configuration"]
        if cfg["mesh"]!=choice["mesh"] or cfg["span_um"]!=choice["span_um"] or cfg["widths_nm"]!=list(widths):
            raise ValueError("The calculated fields use different signed-guide material or source settings.")
        records.append(dict(widths_nm=list(widths),steps=m["actual_steps"],grid=m["full_grid_cells"],
                            cpu_wall_s=m["actual_cpu_wall_s"],receipt_sha256=digest(path/"receipt.json"),
                            field_archives=m["artifacts"],material_delta=max(m["matched_uniform_max_epsilon_delta"],default=0.)))
    straights={}
    for width in (460,500):
        file=reference_folder/f"vector-eme-third-meep-straight-{width}-r{choice['mesh']}.json"
        straight=json.loads(file.read_bytes())
        if straight["reference_sha256"]!=digest(raw/f"THIRD-{width}-{width}"/"receipt.json"):
            raise ValueError("Independent source-purity decision references a different propagated field.")
        straights[width]=dict(file_sha256=digest(file),qualified=straight["physical_purity_gate"],
                             aperture=straight["measurements"][-1],aperture_change=straight["aperture_4_to_5_complex_delta"])
    _,mat,eme_receipt=local_eme(eme)
    finer=json.loads(matched.read_bytes())
    if finer["original_matrix_sha256"]!=eme_receipt["fields_sha256"] or finer["grid"]!=[192,192]:
        raise ValueError("The matched transverse eigenfields do not trace to the original physical ports.")
    fresh=next((sample for sample in finer["measured"] if sample["plane_um"]==1.25 and "S_re" in sample),None)
    fixed={}
    for ap in APERTURES:
        read=stage_reader(raw,"THIRD",ap)
        def physical_basis(data,width):
            template=external(eme,width/1000,data["y"])[2]
            return anchored_basis(data["fields"],data["weights"],template)[0]
        measured=observations(raw,choice["mesh"],ap,"THIRD",read,port_basis=physical_basis)
        units={}
        for width in (460,500):
            d,_=read((width,width));weights=d["weights"]
            coeff=project(d["fields"],physical_basis(d,width),weights)
            units[width]=[float(abs(d["native_alpha"][-1,i,0]/coeff[-1,j,0])**2) for i,j in ((0,0),(1,-1))]
        for direction,widths in enumerate(((500,460),(460,500))):
            d,_=read(widths);r,_=read([widths[0]]*2);step=measured["step"][direction]
            scale=np.sqrt(units[widths[1]][1]/units[widths[0]][0])
            step["calibrated_t"]=[scale*float(v) for v in step["planes"][0]["t"]]
            step["native_total_transmission"]=float(d["native_net_flux"][-1,1]/r["native_net_flux"][-1,0])
            step["native_coherent_reflected_net"]=float(-d["native_scattered_input_flux"][-1]/r["native_net_flux"][-1,0])
        fixed[ap]=measured
    result=[]
    for direction in range(2):
        i,j=(2,5) if direction==0 else (5,2)
        row=fixed[5.]["step"][direction];a=row["planes"][0]
        t,r=complex(*a["t"]),complex(*a["r"])
        T,R=abs(complex(*row["calibrated_t"]))**2,abs(r)**2
        et,er=mat[1.25][j,i],mat[1.25][i,i]
        smaller=fixed[4.]["step"][direction]["planes"][0]
        dt=abs(t-complex(*smaller["t"]));dr=abs(r-complex(*smaller["r"]))
        floor=max(row["weak_r_repeatability_floor"],dr)
        residual=eme_receipt["native_status"]["native_continuity_residuals"][0][i]
        relative=abs(abs(r)-abs(er))/max(abs(er),1e-12)
        phase=float(np.angle(t*et.conjugate()))
        criteria=dict(launch=all(s["qualified"] for s in straights.values()),eme_continuity=residual<=.1,
            through_power=bool(abs(T-abs(et)**2)<=.02),through_phase=abs(phase)<=.08,
            aperture_t=bool(dt<=.01),late=bool(max(a["drift_r"],a["drift_t"])<=.005),
            reflection_absolute=bool(abs(r-er)<=.01),reflection_relative=bool(relative<=.25),
            resolved_reflection=bool(abs(r)>3*floor))
        result.append(dict(input_width_nm=row["widths_nm"][0],Meep_t=a["t"],Meep_t_flux_calibrated=row["calibrated_t"],Meep_r=a["r"],
              native_MPB_T=row["native_MPB_T"],native_MPB_R=row["native_MPB_R"],native_total_axial_T=row["native_total_transmission"],
              calibrated_modal_T=T,modal_R=R,EME_t=[et.real,et.imag],EME_r=[er.real,er.imag],EME_continuity=residual,
              signed_phase_error_rad=phase,reflection_floor=floor,aperture_r_change=dr,aperture_t_change=dt,
              criteria=criteria,qualified=all(criteria.values())))
        axial_budget=[]
        for aperture in APERTURES:
            native=fixed[aperture]["step"][direction]
            forward=native["native_total_transmission"]
            backward=native["native_coherent_reflected_net"]
            axial_budget.append(dict(aperture_um=aperture,total_forward_flux=forward,
                    coherent_backward_flux=backward,uncollected_axial_remainder=1.-forward-backward,
                    forward_native_MPB_modal_power=native["native_MPB_T"],
                    backward_native_MPB_modal_power=native["native_MPB_R"]))
        result[-1]["finite_aperture_axial_flux"]=axial_budget
        if fresh is None:
            result[-1]["matched_r32"]=dict(qualified=False,reason=finer.get("withheld","The registered physical-plane matrix was unavailable."))
        else:
            mf=np.asarray(fresh["S_re"])+1j*np.asarray(fresh["S_im"])
            vt,vr=mf[j,i],mf[i,i]
            fphase=float(np.angle(t*vt.conjugate()))
            src_gate=fresh["port_checks"][i];dest_gate=fresh["port_checks"][j]
            gates=dict(sources=criteria["launch"],incident_and_output_gates=all(src_gate[k] and dest_gate[k] for k in
                           ("native_port","continuity","excess_flux","mesh_complex_stability")),
                       through_power=bool(abs(T-abs(vt)**2)<=.02),through_phase=abs(fphase)<=.08,late=criteria["late"],
                       aperture=criteria["aperture_t"],reflection_absolute=bool(abs(r-vr)<=.01),
                       reflection_relative=bool(abs(abs(r)-abs(vr))/max(abs(vr),1e-12)<=.25),resolved=criteria["resolved_reflection"])
            result[-1]["matched_r32"]=dict(EME_t=[vt.real,vt.imag],EME_r=[vr.real,vr.imag],native_gate_input=src_gate,
                         native_gate_output=dest_gate,EME_interface_continuity=fresh["continuity"][i],signed_phase_difference_rad=fphase,
                         coherent_six_port_flux=fresh["signed_flux"][i],
                         absolute_complex_t_difference=float(abs(t-vt)),absolute_complex_r_difference=float(abs(r-vr)),
                         power_difference=T-float(abs(vt)**2),criteria=gates,qualified=all(gates.values()))
    return dict(reduction_source_sha256={name:digest(Path("scripts")/name) for name in
                    ("compare_third_meep_step.py","compare_open_vector_step.py","compare_vector_step_meep.py","analyze_third_meep_straight.py")},
                matched_EME_sha256=digest(matched),source_factorial_sha256=digest(refinement),chosen_native_source=choice,meep=records,open_EME=eme_receipt,
                signed_reference_planes_um=[-1.25,1.25],angular_frequency_convention="exp(-i omega t)",
                axial_flux_scope="Actual axial Poynting flux at finite collection planes, normalized by the matched straight. "
                    "The signed uncollected remainder includes transverse radiation, finite aperture and numerical uncertainty. "
                    "The simulation has no independent closed-surface radiation monitor.",
                native_straights=straights,apertures=fixed,third_channel=result,
                limitation="The independently sampled physical source, finite transverse mesh and local EME junction controls each retain their own qualification.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("raw","eme","straight_receipts","refinement","matched_eme","output"):p.add_argument(key,type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(evaluate(a.raw,a.eme,a.straight_receipts,a.refinement,a.matched_eme),separators=(",",":"),allow_nan=False)+"\n")
