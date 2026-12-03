"""Registered editable sheet-source controls on native Meep and FDTDX."""
import argparse
import json
from pathlib import Path

import numpy as np


def prepare(data, mesh=14):
    from backend.source_snapshot import source_files
    from backend.study3d import example3d, Waveguide3DConfig

    for path, contents in source_files().items():
        target=data/"frozen"/path.removeprefix("source/")
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and target.read_bytes()!=contents:
            raise ValueError("The frozen numerical implementation has changed.")
        target.write_bytes(contents)
    for solver in ("fdtdx","meep"):
        for name,component,amp,direction in [("ey","Ey",1.,"+"),("ez","Ez",1.,"+"),("ez-negative","Ez",-.5,"+"),("reverse","Ez",1.,"-")]:
            if (solver=="meep" and direction=="-") or (mesh!=14 and (solver!="fdtdx" or name not in ("ez","reverse"))):
                continue
            values=example3d().model_dump(by_alias=True)
            source=dict(x_um=0.,component=component,amplitude=amp)
            if solver=="fdtdx":
                source["direction"]=direction
            points=[dict(x_um=x,y_um=.09,z_um=-.06) for x in (-1.,1.)]
            values.update(resolution=mesh,duration_fs=45.,solver=solver,device="cpu",sheet_source=source,sheet_probes_um=points)
            cfg=Waveguide3DConfig.model_validate(values)
            out=data/(solver+"-"+name);out.mkdir(parents=True,exist_ok=True)
            payload=cfg.model_dump_json(by_alias=True,indent=2)
            if (out/"config.json").exists() and (out/"config.json").read_text()!=payload:
                raise ValueError("The registered sheet-source control input changed.")
            (out/"config.json").write_text(payload)


def load(data,role):
    root=data/role
    with np.load(root/"arrays.npz",allow_pickle=False) as a:
        arrays={k:a[k] for k in ("probe_synchronized_fields","probe_synchronized_time_fs","probe_native_dft","fields")}
    return arrays,json.loads((root/"metadata.json").read_bytes())


def relative(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def flux(a):
    p=a["probe_native_dft"]
    return .5*(p[:,1]*p[:,5].conj()-p[:,2]*p[:,4].conj()).real


def review(data):
    rows={}
    for solver in ("fdtdx","meep"):
        by_name={k:load(data,solver+"-"+k) for k in ("ey","ez","ez-negative")}
        if solver=="fdtdx":
            by_name["reverse"]=load(data,"fdtdx-reverse")
        ey=by_name["ey"][0];ez=by_name["ez"][0];neg=by_name["ez-negative"][0]
        sign={k:relative(neg[k],-.5*ez[k]) for k in ("probe_synchronized_fields","probe_native_dft","fields")}
        drives=[a["probe_native_dft"]/np.linalg.norm(a["probe_native_dft"]) for a in (ey,ez)]
        distance=float(np.linalg.norm(drives[0]-drives[1]))
        p=flux(ez)
        common=dict(signed_negative_half_relative_l2=sign,polarization_unit_vector_distance=distance,
             source_component_peaks={v:float(np.max(abs(a["fields"][i]))) for v,i,a in (("Ey",1,ey),("Ez",2,ez))},
             signed_x_flux_at_left_and_right=p.tolist(),
             qualified_native_dft=all(pt["dft_check_qualified"] for _,m in by_name.values() for pt in m["point_probes"]),
             actual_sources={k:m["source"] for k,(_,m) in by_name.items()},
             max_native_phase_residual=max(pt["dft_max_resolved_phase_residual_rad"] for _,m in by_name.values() for pt in m["point_probes"]),
             field_convention="Sx=0.5 Re(Ey Hz* - Ez Hy*) at each colocated receiver. Finite-window local flux density in relative drive units.")
        if solver=="fdtdx":
            reverse=by_name["reverse"][0];r=flux(reverse)
            parity=np.array([-1,1,1,1,-1,-1])
            expected=ez["probe_native_dft"][::-1]*parity
            error=relative(reverse["probe_native_dft"],expected)
            common.update(reverse_signed_flux=r.tolist(),forward_reverse_complex_mirror_error=error,
                    mirror_agreement=error<=.05,downstream_outward_flux=bool(p[1]>0 and r[0]<0),
                    downstream_to_upstream_abs_flux=[float(abs(p[1]/p[0])),float(abs(r[0]/r[1]))])
        else:
            common["outward_bidirectional_flux"]=bool(p[0]<0<p[1])
        common["signed_drive_and_physical_flux_qualified"]=bool(max(sign.values())<=1e-5 and distance>=.2 and
                all(v>0 for v in common["source_component_peaks"].values()) and common["qualified_native_dft"] and
                common.get("downstream_outward_flux",common.get("outward_bidirectional_flux")))
        rows[solver]=common
    return dict(protocol="docs/verification/guide-sheet-source-protocol.json",physical_runs=7,results=rows,
        signed_drive_and_source_direction_qualified=all(row["signed_drive_and_physical_flux_qualified"] for row in rows.values()),
        fdtdx_mirror_complex_field_gate=rows["fdtdx"]["mirror_agreement"])


def mirror_mesh(data):
    a,m=load(data,"fdtdx-ez")
    b,n=load(data,"fdtdx-reverse")
    expected=a["probe_native_dft"][::-1]*np.array([-1,1,1,1,-1,-1])
    measured=b["probe_native_dft"]
    mask=abs(expected[0])>.1*np.max(abs(expected[0]))
    ratios=measured[0,mask]/expected[0,mask]
    return dict(resolution=m["config"]["resolution"],grid=m["grid_shape"],time_steps=m["time_steps"],
        simulated_time_fs=m["simulated_time_fs"],measurements=[m["performance"],n["performance"]],
        complex_mirror_error=relative(measured,expected),signed_forward_x_flux=flux(a).tolist(),
        signed_reverse_x_flux=flux(b).tolist(),qualified_source_frequency_dft=all(pt["dft_check_qualified"] for v in (m,n) for pt in v["point_probes"]),
        downstream_resolved_components=np.asarray(["Ex","Ey","Ez","Hx","Hy","Hz"])[mask].tolist(),
        downstream_complex_ratio_magnitudes=abs(ratios).tolist(),downstream_phase_residual_rad=np.angle(ratios).tolist())


def compare_meshes(coarse,fine):
    r14,r20=mirror_mesh(coarse),mirror_mesh(fine)
    improvement=1-r20["complex_mirror_error"]/r14["complex_mirror_error"]
    return dict(protocol="docs/verification/guide-sheet-mirror-protocol.json",coarse=r14,fine=r20,
        relative_error_reduction=improvement,registered_relative_improvement_pass=improvement>=.2,
        registered_absolute_fine_pass=r20["complex_mirror_error"]<=.05,
        interpretation="The signed amplitude and polarization controls passed at coarse resolution. The coarse mirror test missed 5%; the independent finer mesh passed. This two-mesh trend is consistent with discretization in the launch and finite grid. It does not identify a unique source of the residual.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=["prepare","review","mirror"])
    p.add_argument("data",type=Path);p.add_argument("output",type=Path,nargs="?");p.add_argument("--mesh",type=int,choices=(14,20),default=14)
    p.add_argument("--fine",type=Path)
    a=p.parse_args()
    if a.action=="prepare":
        prepare(a.data,a.mesh)
    else:
        result=compare_meshes(a.data,a.fine) if a.action=="mirror" else review(a.data)
        a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
