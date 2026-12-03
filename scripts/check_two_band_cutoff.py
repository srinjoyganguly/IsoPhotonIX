"""Exercise the public guided-basis guard on a narrow physical dielectric cross section."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from fdtdx.core.physics.modes import compute_mode

from backend.adapters.fdtdx3d_adapter import grid_layout
from backend.adapters.fdtdx_guide_planes import prepare_basis
from scripts.review_sheet_two_band import sha


def check(config_path):
    cfg=json.loads(config_path.read_bytes())
    layout=grid_layout(cfg);nx,ny,nz=layout["shape"];p=layout["pml_cells"];r=cfg["resolution"]
    core=cfg["geometry"]["objects"][0];box=layout["placement"]["core"]
    y,z=box["start"][1:];wy,wz=box["shape"][1:]
    inv=np.full((3,1,ny,nz),1/cfg["cladding_index"]**2,dtype=np.float32)
    inv[:,:,y:y+wy,z:z+wz]=1/core["refractive_index"]**2
    physical=np.broadcast_to(inv,(3,nx,ny,nz))
    dt=.99/(np.sqrt(3)*r)*1e-6/299792458.
    measured=[]
    for b in (0,1):
        e,_,n=compute_mode(frequency=299792458e6/cfg["wavelength_um"],inv_permittivities=jnp.asarray(inv[:,:,p:-p,p:-p]),
                            inv_permeabilities=1.,resolution=1e-6/r,direction="+",mode_index=b,filter_pol="te",dtype=jnp.float32)
        e=np.asarray(e);measured.append(dict(index=b,neff=float(np.asarray(n).real),
             transverse_ey_fraction=float(np.linalg.norm(e[1])**2/np.linalg.norm(e[1:])**2)))
    reason=None
    try:prepare_basis(cfg,layout,SimpleNamespace(inv_permittivities=physical),dt,2)
    except (ValueError,RuntimeError) as error:reason=str(error)
    return dict(config_sha256=sha(config_path),core_width_um=core["size"]["y"],core_height_um=core["size"]["z"],
                core_index=core["refractive_index"],cladding_index=cfg["cladding_index"],native_modes=measured,
                actual_device=str(jax.devices("cpu")[0]),product_rejection_reason=reason,
                below_cladding_second_mode=measured[1]["neff"]<=cfg["cladding_index"],
                physically_rejected=reason is not None,scope="Real transverse FDTDX eigensolves using the packaged guard; no Maxwell time step was required for the rejected local basis.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("config",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();result=check(a.config);a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    if not result["physically_rejected"]:raise SystemExit("The negative modal control was admitted.")
