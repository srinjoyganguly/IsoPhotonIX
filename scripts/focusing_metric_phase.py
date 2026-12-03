"""Compare finite focusing-grating relative phase and weak return on the filed Ansys planes."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.measure_finite_metric import ROOT, sha
from scripts.calibrate_finite_grating import WL
from scripts.lumerical_grating3d import lp01, model


def reference(path):
    from scripts.phase_component_comparison import optical_sfile
    gold=json.loads((ROOT/"docs/verification/v012-grating-commercial-references.json").read_bytes())["lumerical"]
    if sha(path)!=gold["s_file_sha256"]:
        raise ValueError("The S-parameter file differs from the verified public Ansys download.")
    s,qualified,inside=optical_sfile(path,"grating",WL)
    return dict(source=gold["source"],archive_sha256=gold["archive_sha256"],s_file_sha256=sha(path),
                wavelength_um=WL.tolist(),channels=["S11","S21"],power=(abs(s)**2).tolist(),
                optical_reference_phase_valid=qualified.tolist(),inside=inside.tolist(),
                adjacent_phase_rad=np.angle(s[1:]*s[:-1].conj()).tolist(),
                scope="Four adjacent phase increments and five powers interpolated from the public Ansys optical S-parameter file. The originating filed fiber basis is flagged invalid at its absolute phase gauge.")


def signs(pair,obs,neff):
    m=model(22);mr,r=pair["reference"];md,_=pair["device"]
    x=r["upper_x_edges_um"][:-1];y=r["upper_y_edges_um"][:-1];z=mr["upper_z_colocated_um"]
    theta=np.deg2rad(m["angle_deg"])
    center=m["fiber_center_x"]+z*np.tan(theta)
    field=r["upper"][-1,:,1,:,:,0]
    axis=np.array([np.interp(center,x,[np.interp(0.,y,row) for row in sample]) for sample in field])
    if np.any(abs(axis)<.02*np.max(abs(field),axis=(1,2))):
        raise ValueError("Incoming positive-Ey phase gauge is unresolved.")
    gauge=axis/abs(axis)
    fiber_length=(m["source_z"]-z)/np.cos(theta)
    guide_length=md["output_x_lower_edge_um"]-m["output_x"]
    beta=2*np.pi*np.array([lp01(m["fiber_radius"],m["fiber_core_n"],m["fiber_clad_n"],w)[2]/w for w in WL])
    beta_guide=2*np.pi*np.asarray(neff)/WL
    s11=obs["s11"]*np.exp(2j*beta*fiber_length)/gauge**2
    s21=obs["s21"]*np.exp(1j*(beta*fiber_length+beta_guide*guide_length))/gauge
    return s11,s21,dict(observed_fiber_z_um=z,target_fiber_z_um=m["source_z"],measured_fiber_axis_x_um=center,
                        launch_center_x_um=m["beam_x"],guide_observation_x_um=md["output_x_lower_edge_um"],
                        target_guide_x_um=m["output_x"],fiber_lead_um=fiber_length,guide_lead_um=guide_length,
                        incoming_gauge_real=gauge.real.tolist(),incoming_gauge_imag=gauge.imag.tolist())


def commercial(s11,s21,phase_qualified):
    ref=json.loads((ROOT/"docs/verification/finite-fiber-filed-phase.json").read_bytes())
    np.testing.assert_array_equal(ref["wavelength_um"],WL)
    s=np.column_stack((s11,s21));v=np.asarray(ref["optical_reference_phase_valid"])
    active=v & phase_qualified & (abs(s)>=.02)
    valid=active[1:]&active[:-1]
    residual=np.angle(np.exp(1j*(np.angle(s[1:]*s[:-1].conj())-np.array(ref["adjacent_phase_rad"]))))
    return dict(file=ref["s_file_sha256"],registered_port_gauge="Positive central incoming Ey and strip Ey. Absolute filed fiber phase is unavailable. Signed adjacent increments only.",
                channel_order=ref["channels"],weak_return_power=(abs(s11)**2).tolist(),
                vendor_power=ref["power"],signed_power_errors_pp=(100*(abs(s)**2-np.array(ref["power"]))).tolist(),
                adjacent_phase_qualified=valid.tolist(),
                adjacent_phase_delta_rad=[[float(x) if use else None for x,use in zip(row,mask,strict=True)] for row,mask in zip(residual,valid,strict=True)])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--s-file",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    with a.output.open("x") as fp:
        json.dump(reference(a.s_file),fp,indent=2,allow_nan=False);fp.write("\n")
