"""Probe the independently filed half-cell vertical registration before any loaded-device repeat."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from scripts.audit_ring_filed_mode import FSP_SHA,ROOT,area_operator,coordinates,numeric,verified
from scripts.loaded_ring_x_registration import digest,key,read
from scripts.ring_bent_operator import sample
from scripts.ring_yee_phase import predictions


def case(data,b,mesh,wave,subpixel,radius_crop,bulk=(3.48,1.44),clock_mesh=None):
    receipt,path=read(data,key(clock_mesh or mesh,"bottom-reference"))
    if clock_mesh is None:
        with np.load(path,allow_pickle=False) as raw:
            native=raw["permittivity_cross_section"][[1,2,0]]
        _,ny,nz=native.shape
    else:
        # Preserve the original integer lattice origin while extending the chart beyond the crop.
        ny,nz=2*int(np.ceil(5.5*mesh)),2*int(np.ceil(1.9*mesh))
    dx=1/mesh
    y=(np.arange(ny+1)-ny/2)*dx+7.2
    z=(np.arange(nz+1)-nz/2)*dx+.09
    def cut(a,c):
        return [int(np.argmin(abs(a-(c+v)))) for v in (-radius_crop,radius_crop)]
    y0,y1=cut(y,3.6);z0,z1=cut(z,.09)
    grid=[y[y0:y1+1],z[z0:z1+1]]
    yp,zp=[v[:-1] for v in grid]
    yt,zt=[v-dx/2 for v in grid]
    coords=yp,zp,yt,zt
    # Shift both interfaces together: evaluate the unchanged physical stack half a grid step below each point.
    eps=area_operator((yp,zp-subpixel*dx,yt,zt-subpixel*dx),*bulk)
    if subpixel==0 and clock_mesh is None:
        error=float(np.max(abs(np.asarray(eps)-native[:,y0:y1,z0:z1])))
    else:error=None
    yv,zv,yvt,zvt=coordinates(b)
    e=[]
    for name,source_axes,target_axes in (("y",(yvt,zv),(yt[1:],zp)),("z",(yv,zvt),(yp,zt[1:]))):
        f=numeric(b,"E "+name+"Comp")
        query=np.stack(np.meshgrid(*target_axes,indexing="ij"),axis=-1)
        # Bound guide tails are outside the 3 um filed aperture in the wider crop; zero-extend for tracking only.
        e.append(RegularGridInterpolator(source_axes,f,bounds_error=False,fill_value=0)(query))
    dt=receipt["native"]["time_step_um_c"]*(clock_mesh or mesh)/mesh
    axial=predictions(eps,grid,wave,dx,dt)
    curves={str(sign):sample(eps,coords,wave,e,sign,4) for sign in (-1,1)}
    return dict(source_field_sha256=receipt["arrays_sha256"],max_zero_epsilon_error=error,
                straight=axial,curved=curves,physical_crop_um=radius_crop)


def run(data,project):
    b=verified(project,FSP_SHA)
    folder=ROOT/"docs"/"verification"
    old=json.loads((folder/"ring-filed-mode.json").read_bytes());wave=old["wave_um"]
    budget=json.loads((folder/"ring-detuning-budget.json").read_bytes())
    z=coordinates(b)[1];i=np.searchsorted(z,.09);zf=float((.09-z[i-1])/(z[i]-z[i-1]))
    if abs(zf-.5)>1e-8:raise ValueError("Filed core alignment differs from the registered geometry.")
    cases={};summary={}
    for mesh in (20,24):
        diff={};base_error=0.;tracked=True
        for crop in (1.45,1.65):
            rows=[case(data,b,mesh,wave,s,crop) for s in (0,.5)]
            cases[f"r{mesh}_crop{crop}"]=dict(zero=rows[0],filed_registration=rows[1])
            base_error=max(base_error,rows[0]["max_zero_epsilon_error"])
            d={"straight":rows[1]["straight"]["full"]-rows[0]["straight"]["full"]}
            for s in ("-1","1"):
                a,c=[v["curved"][s] for v in rows]
                d[s]=c["mode"]["neff"]-a["mode"]["neff"]
                tracked &= a["tracked"] and c["tracked"]
            diff[crop]=d
        crop_spread=max(abs(diff[1.65][k]-diff[1.45][k]) for k in diff[1.65])
        orientation=max(abs(d["1"]-d["-1"]) for d in diff.values())
        shifts=[1000*budget["peaks"]["vendor"]["peaks_um"][1]*d[s]/g["loaded_group_index"]
                for d in diff.values() for s in ("-1","1") for origin in ("r24-plus-half-t1","vendor") for g in budget["peaks"][origin]["slopes"]]
        baseline_ok=base_error<=2e-5
        identified=bool(baseline_ok and tracked and orientation<=.002 and crop_spread<=.0008 and min(abs(v) for v in shifts)>=1.
                        and max(shifts)*min(shifts)>0)
        remedy=identified and min(budget["central_target_minus_local_nm"]-abs(budget["central_target_minus_local_nm"]-v) for v in shifts)>=.75
        summary[str(mesh)]=dict(baseline_epsilon_error=base_error,crop_spread=crop_spread,orientation_spread=orientation,
            tracked=tracked,signed_delta_n=diff,conditional_shift_nm=[min(shifts),max(shifts)],identified=identified,remedy_eligible=bool(remedy))
    return dict(protocol_sha256=digest(folder/"ring-vertical-registration-protocol.json"),source_sha256=digest(Path(__file__)),
        budget_sha256=digest(folder/"ring-detuning-budget.json"),project_sha256=FSP_SHA,actual_filed_vertical_fraction=zf,
        cases=cases,summary=summary,schedule_full_r24=bool(summary["24"]["remedy_eligible"] and
            all(v["baseline_epsilon_error"]<=2e-5 for v in summary.values())),scope="Half-cell shift from the actual Ansys z grid. No loaded central peak has been simulated by this cross-sectional test.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("project",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.data,a.project),separators=(",",":"),allow_nan=False)+"\n")
