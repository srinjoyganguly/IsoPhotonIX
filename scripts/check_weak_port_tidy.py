"""Independent local Tidy3D field identification of the recovered near-cutoff physical port."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.interpolate import RegularGridInterpolator
import tidy3d as td
from tidy3d.plugins.mode import ModeSolver

from check_open_lossy_tidy import CLAD, CORE, POINTS, WAVE, overlap, sha
from check_open_guide_tensor import fill_fraction


PROTO=Path("docs/verification/vector-eme-third-tidy-protocol.json")


def solve(raw, native, span, side):
    width=(.5,.46)[side];guess=(1.515,1.466)[side];res=20;dx=1/res
    case=raw/f"w{span}-s{side}";case.mkdir(parents=True,exist_ok=True)
    archive=case/"fields.npz";receipt=case/"receipt.json";source=native/f"w{span}-p0.75"
    identity=dict(native_array_sha256=sha(source/"arrays.npz"),native_metadata_sha256=sha(source/"metadata.json"),
                  protocol_sha256=sha(PROTO),script_sha256=sha(Path(__file__)),td=td.__version__)
    if receipt.exists():
        old=json.loads(receipt.read_bytes())
        if old["sources"]!=identity or old["native_tidy_sha256"]!=sha(archive):
            raise ValueError("A previously retained vendor or native input changed.")
        return old
    structure=json.loads((source/"metadata.json").read_bytes())
    m=structure["wavelengths"][0]["modes"][side][2]
    if "open_port_identity" not in m or m["open_port_identity"]["tangential_EH_overlap"]<.95:
        raise ValueError("The physical third open port must first be identified by the native field control.")
    freq=td.C_0/WAVE
    edges=np.linspace(-span/2,span/2,int(span*res)+1)
    grid=td.GridSpec(grid_x=td.UniformGrid(dl=.05),grid_y=td.CustomGridBoundaries(coords=edges),grid_z=td.CustomGridBoundaries(coords=edges))
    template=td.Simulation(size=(.2,span,span),grid_spec=grid,medium=td.Medium(permittivity=CLAD**2),
                    boundary_spec=td.BoundarySpec.all_sides(boundary=td.Periodic()),run_time=1e-12)
    spec=td.ModeSpec(num_modes=3,target_neff=guess,precision="double",num_pml=(15,15))
    sample=ModeSolver(simulation=template,plane=td.Box(size=(0,span,span)),mode_spec=spec,freqs=[freq])
    diagonal={};expected={}
    oxide,core=CLAD**2,CORE**2
    for field,key in (("Ex","xx"),("Ey","yy"),("Ez","zz")):
        grid_pos=template.epsilon_on_grid(sample._solver_grid,field,freq).isel(x=0).transpose("y","z")
        y,z=grid_pos.y.values,grid_pos.z.values
        fy=fill_fraction(y,width/2,dx)[:,None];fz=fill_fraction(z,.11,dx)[None,:]
        if field=="Ex":value=oxide+fy*fz*(core-oxide)
        elif field=="Ey":value=(1-fz)*oxide+fz/(fy/core+(1-fy)/oxide)
        else:value=(1-fy)*oxide+fy/(fz/core+(1-fz)/oxide)
        expected[field]=value
        dielectric=td.SpatialDataArray(value[None,:,:],coords={"x":[0.],"y":y,"z":z})
        diagonal[key]=td.CustomMedium.from_eps_raw(dielectric,freq=freq,interp_method="nearest")
    sim=template.updated_copy(structures=[td.Structure(geometry=td.Box(size=(td.inf,td.inf,td.inf)),medium=td.CustomAnisotropicMedium(**diagonal))])
    solver=sample.updated_copy(simulation=sim)
    err={name:float(np.max(abs(sim.epsilon_on_grid(solver._solver_grid,name,freq).isel(x=0).transpose("y","z").values-v))) for name,v in expected.items()}
    if max(err.values())>2e-5:raise ValueError("The native tensor at an independent Yee site differed.")
    started=perf_counter();modes=solver.solve();elapsed=perf_counter()-started
    measured=[]
    for which in range(3):
        tangential=[]
        for name in ("Ey","Ez","Hy","Hz"):
            q=getattr(modes,name).isel(x=0,f=0,mode_index=which).transpose("y","z")
            tangential.append(RegularGridInterpolator((q.y.values,q.z.values),q.values,bounds_error=True)(POINTS))
        measured.append(tangential)
    with np.load(source/"arrays.npz",allow_pickle=False) as a:
        e,h=a["E"][side,2],a["H"][side,2]
        n=a["beta"][0,side,2]*WAVE/(2*np.pi)
    node=edges[:-1];half=node+dx/2
    physical=[RegularGridInterpolator(coords,component,bounds_error=True)(POINTS) for coords,component in
              (((half,node),e[1]),((node,half),e[2]),((node,half),h[1]),((half,node),h[2]))]
    scores=[overlap(np.asarray(candidate),np.asarray(physical)) for candidate in measured]
    order=np.argsort(scores)[::-1];chosen=int(order[0]);margin=float(scores[chosen]-scores[order[1]])
    indices=modes.n_complex.values.ravel();delta=float(abs(indices[chosen].real/n.real-1))
    if not np.isfinite(measured).all() or not np.isfinite(indices).all():raise ValueError("Nonfinite independently acquired modal fields.")
    np.savez_compressed(archive,tangential_EH=np.array(measured),n_eff=indices,y_um=POINTS[:,0,0],z_um=POINTS[0,:,1])
    row=dict(sources=identity,nominal_width_um=width,transverse_window_um=span,pml_um=.75,target_n=guess,local_cpu_seconds=elapsed,
             native_n=[n.real,n.imag],tidy_n=[[v.real,v.imag] for v in indices],selected_candidate=chosen,
             field_overlaps=scores,identity_margin=margin,relative_real_index_error=delta,tensor_max_sample_error=err,
             gates=dict(identity=scores[chosen]>=.95 and margin>=.05,real_index=delta<=.005),native_tidy_sha256=sha(archive))
    receipt.write_text(json.dumps(row,allow_nan=False,indent=2)+"\n")
    print(span,width,indices[chosen],scores[chosen],margin,delta,round(elapsed,2),flush=True)
    return row


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path);p.add_argument("recovered",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args()
    cases=[solve(a.raw,a.recovered,span,side) for span in (6.,7.5) for side in (0,1)]
    a.output.write_text(json.dumps(dict(protocol_sha256=sha(PROTO),cases=cases),separators=(",",":"),allow_nan=False)+"\n")
