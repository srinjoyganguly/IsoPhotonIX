"""Independent full-vector MPB mode versus actual finite-height FDTDX plane-to-plane phase."""
import argparse
import json
from pathlib import Path

import meep as mp
from meep import mpb
import numpy as np

from backend.adapters.fdtdx3d_adapter import grid_layout


def solve(config, realized):
    g=config["geometry"];layout=grid_layout(config);r=config["resolution"]
    axes=np.asarray(layout["shape"]);p=layout["pml_cells"];span=(axes-2*p)/r
    yspan,zspan=span[1:];by_id={v["id"]:v for v in g["objects"]}
    obj=by_id["core"]
    if realized:
        box=layout["placement"]["core"]
        size=np.asarray(box["shape"])/r
        origin=(np.asarray(box["start"])+np.asarray(box["shape"])/2-axes/2)/r
        width,height=size[1:];yc,zc=origin[1:]
    else:
        width,height=(obj["size"][k] for k in "yz")
        yc,zc=(obj["position"][k] for k in "yz")
    lower_z=-zspan/2;substrate_top=zc-height/2
    solids=[mp.Block(center=mp.Vector3(0,0,(lower_z+substrate_top)/2),
                size=mp.Vector3(mp.inf,mp.inf,substrate_top-lower_z),material=mp.Medium(index=by_id["substrate"]["refractive_index"])),
            mp.Block(center=mp.Vector3(0,yc,zc),size=mp.Vector3(mp.inf,width,height),material=mp.Medium(index=obj["refractive_index"]))]
    ms=mpb.ModeSolver(geometry_lattice=mp.Lattice(size=mp.Vector3(0,yspan,zspan)),geometry=solids,
           default_material=mp.Medium(index=config["cladding_index"]),resolution=r,num_bands=1,
           deterministic=True,tolerance=1e-10,mesh_size=5)
    f=1/config["wavelength_um"];clad=by_id["substrate"]["refractive_index"];core=obj["refractive_index"]
    raw={}
    def capture(s,band):
        es=np.asarray(s.get_efield(band,bloch_phase=False)).reshape((-1,3))
        sums=np.sum(abs(es)**2,axis=0)
        raw["ey_fraction_transverse"]=float(sums[1]/sum(sums[1:]))
        raw["frequency_residual_per_um"]=abs(float(s.freqs[band-1])-f)
        raw["group_velocity_over_c"]=float(s.compute_one_group_velocity_component(mp.Vector3(1,0,0),band))
    beta=ms.find_k(mp.NO_PARITY,f,1,1,mp.Vector3(1,0,0),1e-10,.5*(clad+core)*f,clad*f*(1+1e-8),core*f*(1-1e-8),capture)[0]
    neff=float(beta/f)
    if not (clad<neff<core and raw["ey_fraction_transverse"]>.5 and raw["group_velocity_over_c"]>0):
        raise ValueError("Independent first MPB root is not the forward guided quasi-TE mode.")
    return dict(neff=neff,actual_core_width_height_um=[width,height],actual_core_center_yz_um=[yc,zc],
                transverse_aperture_um=[yspan,zspan],**raw)


def review(data):
    mp.verbosity(0);result={}
    for r in (14,20):
        cfg=json.loads((data/f"r{r}-fwd-100"/"config.json").read_bytes())
        states={key:solve(cfg,key=="realized_voxels") for key in ("nominal_cad","realized_voxels")}
        for name,record in states.items():
            errors={}
            for role in ("fwd","rev"):
                with np.load(data/f"r{r}-{role}-100"/"arrays.npz") as a:
                    n=float(a["receiver_neff"]);s=a["modal_amplitudes"][:,0]
                    j0,j1,branch=(2,3,0) if role=="fwd" else (1,0,1)
                    length=abs(a["monitor_x_um"][j1]-a["monitor_x_um"][j0])
                    phase=2*np.pi*record["neff"]*length/cfg["wavelength_um"]
                    error=float(np.angle(s[j1,branch]/s[j0,branch]*np.exp(-1j*phase)))
                    errors[role]=error
            record.update(fdtdx_neff=n,index_difference=record["neff"]-n,measured_phase_error_rad=errors,
                        gate=bool(abs(n-record["neff"])<=.03 and max(abs(v) for v in errors.values())<=.15))
        result[str(r)]=states
    return dict(protocol="docs/verification/guide-sheet-independent-mode-protocol.json",meep_version=mp.__version__,
        independent_solver="MPB full-vector fixed-frequency first band, periodic in Y and Z; native Meep/MPB subpixel geometry.",
        meshes=result,all_realized_gates_pass=all(v["realized_voxels"]["gate"] for v in result.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(review(a.data),indent=2,allow_nan=False)+"\n")
