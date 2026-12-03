"""Grade the registered four-receiver native FDTDX experiment from its full signed apertures."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from backend.adapters.fdtdx_ports3d_adapter import modal_amplitudes


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def measurement(path):
    meta=json.loads((path/"metadata.json").read_bytes())
    sign=1 if meta["source"]["direction"]=="+" else -1
    with np.load(path/"arrays.npz",allow_pickle=False) as a:
        x=a["monitor_x_um"];area=a["monitor_plane_area_um2"].item()
        e=a["receiver_mode_e"];h=a["receiver_mode_h"];index=a["receiver_neff"].item()
        basis_power=a["receiver_basis_power"].item()
        # A known mixture on the *measured* eigenmode tests absolute normalization, sign and complex phase.
        target=np.array([.54+.23j,-.19+.41j])
        plus,minus=target
        known=np.concatenate(((plus+minus)*e,(plus-minus)*h))/np.sqrt(basis_power)
        recovered,norm=modal_amplitudes(known[None],e[None],h[None],area)
        mix_error=float(np.linalg.norm(recovered[0]-target)/np.linalg.norm(target))
        p=a["monitor_phasors"].astype(np.complex128)
        s=a["modal_amplitudes"][:,0]
        flux=.5*area*np.sum(np.real(p[:,1]*p[:,5].conj()-p[:,2]*p[:,4].conj()),axis=(1,2))
        native=np.asarray([m["total_flux"] for m in meta["monitor_ports"]])
        err=float(np.max(abs(flux-native)/np.maximum(abs(flux),1e-16)))
        selected=abs(s[:,0])**2-abs(s[:,1])**2
        far=[2,3] if sign==1 else [1,0];branch=0 if sign==1 else 1
        purity=abs(s[far,branch])**2/np.sum(abs(s[far])**2,axis=1)
        phase_ratio=s[far[1],branch]/s[far[0],branch]
        expected=2*np.pi*index*abs(x[far[1]]-x[far[0]])/meta["config"]["wavelength_um"]
        phase_error=float(np.angle(phase_ratio*np.exp(-1j*expected)))
        power=(abs(s[far,branch])**2).tolist()
        checks=dict(real_six_component_apertures=bool(p.shape[:2]==(4,6) and np.isfinite(p).all()),
                    power_unit_complex_mixture=mix_error<=1e-6,
                    net_transverse_flux_reintegration=err<=1e-6,
                    expected_downstream_flux=bool(np.all(sign*flux[far]>0)),
                    expected_direction_purity=bool(min(purity)>.9),
                    longitudinal_phase=abs(phase_error)<=.15)
        return dict(mesh=meta["config"]["resolution"],direction=sign,duration_fs=meta["simulated_time_fs"],
            steps=meta["time_steps"],grid=meta["grid_shape"],aperture_shape=list(p.shape),actual_receiver_x_um=x.tolist(),
            native_effective_index=index,absolute_error_known_complex_mixture=mix_error,relative_error_reintegrated_signed_flux=err,
            native_net_flux=flux.tolist(),selected_mode_signed_net_flux=selected.tolist(),unselected_signed_flux=(flux-selected).tolist(),
            downstream_directional_purity=purity.tolist(),downstream_selected_power=power,
            downstream_complex_ratio=[float(phase_ratio.real),float(phase_ratio.imag)],
            expected_phase_advance_rad=float(expected),wrapped_phase_residual_rad=phase_error,
            edge_mode_intensity_fraction=meta["modal_basis"]["edge_electric_l2_fraction"][0],
            performance=meta["performance"],arrays_sha256=sha(path/"arrays.npz"),
            checks=checks,qualified=all(checks.values()))


def review(data):
    rows={key:measurement(data/key) for key in ("r14-fwd-100","r14-rev-100","r14-fwd-60","r20-fwd-100","r20-rev-100")}
    mirror={}
    for mesh in (14,20):
        forward,reverse=[np.asarray(rows[f"r{mesh}-{name}-100"]["downstream_selected_power"]) for name in ("fwd","rev")]
        err=np.abs(forward-reverse)/np.maximum(forward,reverse)
        mirror[str(mesh)]=dict(relative_differences=err.tolist(),passed=bool(max(err)<=.1))
    drift=abs(rows["r14-fwd-100"]["wrapped_phase_residual_rad"]-rows["r14-fwd-60"]["wrapped_phase_residual_rad"])
    return dict(protocol="docs/verification/guide-sheet-modal-receiver-protocol.json",physical_runs=rows,
        directional_power_mirror=mirror,coarse_duration_phase_drift_rad=drift,duration_gate=drift<=.10,
        both_long_meshes_qualified=all(r["qualified"] for k,r in rows.items() if k.endswith("100")),
        qualified=all(v["passed"] for v in mirror.values()) and drift<=.10 and all(r["qualified"] for r in rows.values()),
        convention="Physical +X/-X amplitudes share the phase anchor of the local fundamental quasi-TE branch. Residual signed power includes radiation and other modes. No independently normalized S parameters are inferred.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(review(a.data),indent=2,allow_nan=False)+"\n")
