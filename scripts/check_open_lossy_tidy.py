"""Independently compare finite-height complex waveguide modes with the locally installed Tidy3D plugin."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.interpolate import RegularGridInterpolator
import tidy3d as td
from tidy3d.plugins.mode import ModeSolver


WAVE=1.55
K0=2*np.pi/WAVE
CORE=np.sqrt(12.075663669334666)
CLAD=np.sqrt(2.1249983698346497)
PROTOCOL=Path("docs/verification/vector-lossy-tidy-protocol.json")
YY,ZZ=np.meshgrid(np.linspace(-1.,1.,81),np.linspace(-.6,.6,49),indexing="ij")
POINTS=np.stack([YY,ZZ],axis=-1)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def boundaries(face,span,res):
    axis=[0.]
    for end in (face,.65):
        count=math.ceil((end-axis[-1])*res)
        axis.extend(np.linspace(axis[-1],end,count+1)[1:])
    edge=span/2-.4;step=1/res
    while axis[-1]<edge:
        step=min(.075,1.2*step);axis.append(min(edge,axis[-1]+step))
    axis.extend(np.linspace(edge,span/2,math.ceil(.4*res)+1)[1:])
    return np.r_[-np.asarray(axis[1:])[::-1],axis]


def fields_from_sampler(mode):
    output=[]
    for name in ("Ey","Ez","Hy","Hz"):
        component=getattr(mode,name).isel(f=0,mode_index=0,x=0).transpose("y","z")
        output.append(RegularGridInterpolator((component.coords["y"].values,component.coords["z"].values),
                                             component.values,bounds_error=True)(POINTS))
    return np.stack(output)


def run_stage(raw,res,span,extinction):
    folder=raw/f"r{res}-w{span}-k{extinction}";folder.mkdir(parents=True,exist_ok=True)
    path,marker=folder/"fields.npz",folder/"receipt.json"
    cfg=dict(resolution=res,span_um=span,k=extinction,tidy3d=td.__version__,source_sha256=sha(Path(__file__)),protocol_sha256=sha(PROTOCOL))
    if marker.exists():
        row=json.loads(marker.read_bytes())
        if row["config"]!=cfg or row["fields_sha256"]!=sha(path):raise ValueError("Existing Tidy3D local acquisition changed.")
        return row
    if path.exists():raise ValueError("Uncertified Tidy3D field archive exists.")
    y,z=boundaries(.25,span,res),boundaries(.11,span,res)
    freq=td.C_0/WAVE
    silicon=td.Medium.from_nk(n=float(CORE),k=extinction,freq=freq)
    got=complex(silicon.eps_model(freq))
    if abs(got-complex(CORE,extinction)**2)>1e-10:raise ValueError("Tidy3D constitutive material differs at the specified optical frequency.")
    structure=td.Structure(geometry=td.Box(size=(td.inf,.5,.22)),medium=silicon)
    sim=td.Simulation(size=(.2,span,span),run_time=1e-12,medium=td.Medium(permittivity=CLAD**2),
        structures=[structure],grid_spec=td.GridSpec(grid_x=td.UniformGrid(dl=.05),
            grid_y=td.CustomGridBoundaries(coords=y),grid_z=td.CustomGridBoundaries(coords=z)),
        boundary_spec=td.BoundarySpec.all_sides(boundary=td.Periodic()))
    layers=math.ceil(.4*res)
    solver=ModeSolver(simulation=sim,plane=td.Box(size=(0.,span,span)),
        mode_spec=td.ModeSpec(num_modes=1,target_neff=1.80,precision="double",num_pml=(layers,layers)),freqs=[freq])
    start=perf_counter();result=solver.solve();wall=perf_counter()-start
    n=complex(result.n_complex.values.ravel()[0])
    fields=fields_from_sampler(result)
    if not np.isfinite(fields).all() or not np.isfinite(n):raise ValueError("Tidy3D local solver returned nonfinite data.")
    np.savez_compressed(path,tangential_EH=fields,y_um=YY[:,0],z_um=ZZ[0],y_boundaries=y,z_boundaries=z)
    row=dict(config=cfg,n_eff=[n.real,n.imag],cpu_wall_s=wall,grid_shape=[len(y)-1,len(z)-1],num_pml=[layers,layers],
        actual_pml_um=[float(y[layers]-y[0]),float(z[layers]-z[0])],core_epsilon=[got.real,got.imag],fields_sha256=sha(path))
    marker.write_text(json.dumps(row,indent=2,allow_nan=False)+"\n")
    print(res,span,extinction,n,round(wall,2),flush=True);return row


def native(root,res,k):
    folder=root/f"r{res}-w3.0-p0.4-k{k}";r=json.loads((folder/"receipt.json").read_bytes())
    if r["array_sha256"]!=sha(folder/"fields.npz"):raise ValueError("Native comparison basis identity changed.")
    with np.load(folder/"fields.npz",allow_pickle=False) as a:
        E,H=a["E"][0],a["H"][0];n=E.shape[1];node=(np.arange(n)-n/2)/res;half=node+.5/res
        sample=[RegularGridInterpolator(axes,v,bounds_error=True)(POINTS) for axes,v in
                (((half,node),E[1]),((node,half),E[2]),((node,half),H[1]),((half,node),H[2]))]
    return complex(*r["modes"][0]["n_eff"]),np.array(sample),r["array_sha256"]


def overlap(a,b):
    w=np.ones(YY.shape);w[[0,-1],:]*=.5;w[:,[0,-1]]*=.5;w=np.sqrt(w)
    def normalized(v):
        f=(w*v).ravel();return f/np.linalg.norm(f)
    return float(abs((np.vdot(normalized(a[:2]),normalized(b[:2]))+np.vdot(normalized(a[2:]),normalized(b[2:])))/2))


def compare(raw,independent):
    points=[(r,s) for r,s in ((28,3.),(40,3.),(80,3.),(40,5.))]
    rows={};summary=[]
    for res,span in points:
        measured={k:run_stage(raw,res,span,k) for k in (0.,.001)}
        n={k:complex(*r["n_eff"]) for k,r in measured.items()}
        alpha=2*K0*(n[.001].imag-n[0.].imag)
        row=dict(resolution=res,span_um=span,measurements=list(measured.values()),incremental_power_attenuation_per_um=float(alpha))
        if res in (28,40) and span==3.:
            checks=[]
            native_n={}
            for k in (0.,.001):
                ni,fields,identity=native(independent,res,k);native_n[k]=ni
                with np.load(raw/f"r{res}-w{span}-k{k}"/"fields.npz",allow_pickle=False) as f:field_identity=overlap(f["tangential_EH"],fields)
                checks.append(dict(k=k,native_n=[ni.real,ni.imag],native_sha256=identity,
                    relative_real_index_error=float(abs(ni.real-n[k].real)/abs(n[k].real)),field_overlap=field_identity))
            ai=2*K0*(native_n[.001].imag-native_n[0.].imag)
            row.update(native_incremental_attenuation_per_um=float(ai),relative_attenuation_error=float(abs(ai-alpha)/abs(alpha)),native_comparison=checks)
        rows[res,span]=row;summary.append(row)
    coarse,fine=rows[40,3.],rows[80,3.]
    alpha=lambda row:row["incremental_power_attenuation_per_um"]
    neff=lambda row:row["measurements"][1]["n_eff"][0]
    grid=dict(relative_real_index_change=float(abs(neff(coarse)/neff(fine)-1)),relative_incremental_alpha_change=float(abs(alpha(coarse)/alpha(fine)-1)))
    large=rows[40,5.];window=dict(relative_real_index_change=float(abs(neff(coarse)/neff(large)-1)),
                                 relative_incremental_alpha_change=float(abs(alpha(coarse)/alpha(large)-1)))
    checks=[v for row in summary if "native_comparison" in row for v in row["native_comparison"]]
    gates=dict(real_axis=all(v["relative_real_index_error"]<=.005 for v in checks),field_identity=all(v["field_overlap"]>=.95 for v in checks),
               incremental_loss=all(row["relative_attenuation_error"]<=.05 for row in summary if "relative_attenuation_error" in row),
               external_mesh=grid["relative_real_index_change"]<=.005 and grid["relative_incremental_alpha_change"]<=.03)
    return dict(cases=summary,tidy_40_to_80=grid,tidy_3_to_5_um=window,gates=gates,local_solver="Tidy3D local CPU eigenmode solver")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("native",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    a.output.write_text(json.dumps(compare(a.raw,a.native),separators=(",",":"),allow_nan=False)+"\n")
