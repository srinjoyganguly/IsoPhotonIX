"""Recover mode purity and physical net power directly from certified native Meep DFT accumulators."""
import argparse
import json
import os
from pathlib import Path

import meep as mp
import numpy as np

from compare_vector_step_meep import checksum, field_power, port_mode, project, observations, pair
from measure_vector_step_meep import CLAD, FREQ, connected_strip, stage_name


def measure(raw,mesh,span,pol,width,candidate="block"):
    name=stage_name(mesh,span,pol,(width,width));folder=raw/name
    checked=json.loads((folder/"receipt.json").read_bytes())
    if checksum(folder/"fields.npz")!=checked["archive_sha256"]:raise ValueError("Certified straight data changed.")
    te=pol=="TE";parity=mp.ODD_Y+mp.EVEN_Z if te else mp.EVEN_Y+mp.ODD_Z
    settings=dict(geometry=[connected_strip(width,width)])
    if candidate!="block":
        from measure_continuous_step import representation
        settings=representation(candidate,(width,width))
    sim=mp.Simulation(cell_size=mp.Vector3(6.,span,span),resolution=mesh,Courant=.5,k_point=mp.Vector3(),
        default_material=mp.Medium(epsilon=CLAD),eps_averaging=True,**settings,
        symmetries=[mp.Mirror(mp.Y,phase=-1 if te else 1),mp.Mirror(mp.Z,phase=1 if te else -1)],boundary_layers=[mp.PML(.625,direction=mp.X)])
    # Allocate electromagnetic fields in the matching 3D parity subspace. Restoring the full
    # saved DFT arrays below replaces any contribution from this zero-duration setup.
    sim.change_sources([mp.Source(mp.GaussianSource(FREQ,fwidth=.22,cutoff=3.5),component=mp.Ey if te else mp.Ez,
                                  center=mp.Vector3(-1.875))])
    probe=sim.add_flux(FREQ,0,1,mp.FluxRegion(center=mp.Vector3(-1.25),size=mp.Vector3(0,span,span),direction=mp.X))
    try:
        sim.run(until=0);base=sim.get_flux_data(probe)
        with np.load(folder/"fields.npz",allow_pickle=False) as a:
            e,h=a["incident_flux_E"][-1],a["incident_flux_H"][-1]
            if e.shape!=base.E.shape or h.shape!=base.H.shape:raise ValueError("Native flux ownership or grid changed.")
            sim.load_flux_data(probe,type(base)(e,h))
            flux=float(mp.get_fluxes(probe)[0]);amplitudes=sim.get_eigenmode_coefficients(probe,[1],eig_parity=parity,eig_tolerance=1e-10).alpha[0,0]
            original=a["native_alpha"][-1,0];dif=float(max(abs(abs(amplitudes)**2-abs(original)**2)))
            if dif>1e-6*max(abs(original)**2):raise ValueError("Stored flux did not reproduce original mode powers.")
            q=abs(amplitudes)**2
            f=field_power(a["fields"],a["weights"])[-1]
            port=port_mode(a,pol,span);signed=project(a["fields"],port,a["weights"])[-1]
            conversion=abs(a["native_alpha"][-1,-1,0]/signed[-1,0])**2
            return dict(mesh=mesh,span_um=span,pol=pol,width_nm=round(1000*width),archive_sha256=checked["archive_sha256"],
                native_total_incident_net_flux=flux,native_mpb_incident_power=float(q[0]),native_mpb_backward_power=float(q[1]),
                native_fundamental_net_fraction=float((q[0]-q[1])/flux),native_backward_fraction=float(q[1]/q[0]),
                centered_input_axial_flux=float(f[0]),centered_output_axial_flux=float(f[3]),native_to_centered_modal_power_scale=float(conversion),
                native_to_centered_input_power_scale=float(abs(original[0]/signed[0,0])**2),
                restored_native_power_max_abs_delta=dif)
    finally:sim.reset_meep()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("output",type=Path);p.add_argument("--available",action="store_true");p.add_argument("--candidate",choices=("block","binary-function"),default="block");a=p.parse_args()
    mp.verbosity(0);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});rows=[];corrected=[]
    for mesh,span in ((24,3.),(32,3.),(24,4.5)):
        for pol in ("TE","TM"):
            for width in (.5,.46):
                if a.available and not (a.raw/stage_name(mesh,span,pol,(width,width))/"receipt.json").is_file():continue
                rows.append(measure(a.raw,mesh,span,pol,width,a.candidate))
            case=[r for r in rows if (r["mesh"],r["span_um"],r["pol"])==(mesh,span,pol)]
            if len(case)!=2 or not all((a.raw/stage_name(mesh,span,pol,widths)/"receipt.json").is_file() for widths in ((.5,.46),(.46,.5))):continue
            factors={r["width_nm"]:r for r in case}
            for d in observations(a.raw,mesh,span,pol)["step"]:
                src,dst=d["widths_nm"];m=d["planes"][0]
                q0=factors[src]["native_to_centered_input_power_scale"];q1=factors[dst]["native_to_centered_modal_power_scale"]
                ratio=q1/q0;t=complex(*m["t"])*np.sqrt(ratio)
                corrected.append(dict(mesh=mesh,span_um=span,polarization=pol,widths_nm=[src,dst],input_unit_ratio=q0,output_unit_ratio=q1,
                    centered_raw_T=m["T"],calibrated_t=pair(t),calibrated_T=float(abs(t)**2),independent_MPB_T=d["native_MPB_T"],
                    remaining_T_spread=float(abs(abs(t)**2-d["native_MPB_T"]))))
    a.output.write_text(json.dumps(dict(candidate=a.candidate,uniform=rows,calibrated_through=corrected),separators=(",",":"),allow_nan=False)+"\n")
