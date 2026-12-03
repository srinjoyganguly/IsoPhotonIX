"""Solve independent native MPB bands and sample signed E/H on the actual receiving lattice."""
import argparse
import json
from pathlib import Path

import meep as mp
from meep import mpb
import numpy as np

from backend.adapters.fdtdx3d_adapter import grid_layout


def sample(ms, y, z):
    return np.moveaxis(np.array([[tuple(ms.get_field_point(mp.Vector3(0,float(yy),float(zz))))
                                  for zz in z] for yy in y]),-1,0)


def solve(config,dest):
    mp.verbosity(0)
    r=config["resolution"];native=grid_layout(config);nx,ny,nz=native["shape"]
    p=native["pml_cells"];b=native["placement"]["core"]
    y=(np.arange(p,ny-p)-ny/2)/r;z=(np.arange(p,nz-p)+.5-nz/2)/r
    dy,dz=len(y)/r,len(z)/r
    cy,cz=(np.asarray(b["start"])[1:]+np.asarray(b["shape"])[1:]/2-np.array([ny,nz])/2)/r
    wy,wz=np.asarray(b["shape"])[1:]/r
    core=next(v["refractive_index"] for v in config["geometry"]["objects"] if v["id"]=="core")
    clad=config["cladding_index"];f=1/config["wavelength_um"]
    ms=mpb.ModeSolver(geometry_lattice=mp.Lattice(size=mp.Vector3(0,dy,dz)),
        geometry=[mp.Block(center=mp.Vector3(0,cy,cz),size=mp.Vector3(mp.inf,wy,wz),material=mp.Medium(index=core))],
        default_material=mp.Medium(index=clad),resolution=r,num_bands=4,deterministic=True,tolerance=1e-10,mesh_size=5)
    records=[];arrays={"y_um":y,"z_um":z}
    for bnum in range(1,5):
        value={}
        def capture(s,band):
            s.get_efield(band,bloch_phase=False);e=sample(s,y,z)
            mirror=sample(s,2*cy-y,z)[1]
            s.get_hfield(band,bloch_phase=False);h=sample(s,y,z)
            ey=e[1]
            py=float(np.vdot(ey,mirror).real/(np.linalg.norm(ey)*np.linalg.norm(mirror)))
            te=float(np.linalg.norm(ey)**2/np.linalg.norm(e[1:])**2)
            signed=.5/r**2*np.sum(e[1]*h[2].conj()-e[2]*h[1].conj()).real
            value.update(y_parity=py,ey_transverse_fraction=te,signed_forward_flux=float(signed),
                         group_velocity_over_c=float(s.compute_one_group_velocity_component(mp.Vector3(1,0,0),band)),
                         frequency_residual=abs(float(s.freqs[band-1])-f))
            arrays[f"e{bnum}"]=e;arrays[f"h{bnum}"]=h
        root=ms.find_k(mp.NO_PARITY,f,bnum,bnum,mp.Vector3(1,0,0),1e-10,.5*(core+clad)*f,clad*f,core*f)[0]
        # MPB find_k callbacks enumerate from 1 even when band_min is larger.
        # Re-solve at this independently established k and sample the exact physical band.
        ms.num_bands=bnum
        ms.k_points=[mp.Vector3(root,0,0)]
        ms.run()
        capture(ms,bnum)
        if value["frequency_residual"]>1e-7:
            raise ValueError("The sampled MPB field does not belong to the target frequency.")
        records.append(dict(native_band=bnum,neff=float(root/f),**value))
    dest.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest/"fields.npz",**arrays)
    (dest/"modes.json").write_text(json.dumps(dict(meep_version=mp.__version__,mesh=r,
        core_width_height_um=[wy,wz],core_center_yz_um=[cy,cz],transverse_aperture_um=[dy,dz],
        eigensolver="Fixed-frequency 3D-vector MPB find_k; original material and sampled native YZ coordinates",bands=records),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("config",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();solve(json.loads(a.config.read_bytes()),a.output)
