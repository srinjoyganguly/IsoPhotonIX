"""Render the signed propagated FDTDX fields and independent MPB fields on shared coordinates."""
import argparse
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image


def normalized(ey, reference):
    phase=np.vdot(reference,ey)
    if abs(phase)==0:raise ValueError("Signed field shape has zero overlap with its phase reference.")
    value=np.real(ey*np.exp(-1j*np.angle(phase)))
    return value/np.max(abs(value))


def plot(data,output,r):
    mpb=data/f"mpb-certified-r{r}"
    rows=json.loads((mpb/"modes.json").read_bytes())
    fig,axes=plt.subplots(2,2,figsize=(7.6,5.),layout="constrained",sharex=True,sharey=True)
    with np.load(mpb/"fields.npz") as independent:
        for i,name in enumerate(("Even","Odd")):
            bands=[b for b in rows["bands"] if b["ey_transverse_fraction"]>=.5 and (-1)**i*b["y_parity"]>=.8
                   and b["frequency_residual"]<=1e-7 and b["signed_forward_flux"]>0]
            if len(bands)!=1:raise ValueError("Independent physical mode identity is ambiguous.")
            band=bands[0]["native_band"]
            with np.load(data/f"r{r}-b{i+1}-positive"/"arrays.npz") as a:
                y,z=a["monitor_plane_y_um"],a["monitor_plane_z_um"]
                center=rows["core_center_yz_um"];size=rows["core_width_height_um"]
                j=np.flatnonzero(np.isclose(a["monitor_x_um"],.5))
                if len(j)!=1:raise ValueError("Missing positive receiving plane.")
                canonical=a["receiver_mode_e"][i,1]
                fields=(normalized(a["monitor_phasors"][j[0],1],canonical),
                        normalized(independent["e"+str(band)][1],canonical))
                labels=(f"FDTDX · {name.lower()} launch",f"Meep/MPB · native band {band}")
                for k,(mat,label) in enumerate(zip(fields,labels)):
                    ax=axes[i,k]
                    im=ax.pcolormesh(y,z,mat.T,cmap="RdBu_r",shading="nearest",vmin=-1,vmax=1,rasterized=True)
                    ax.add_patch(Rectangle((center[0]-.5*size[0],center[1]-.5*size[1]),*size,
                                           edgecolor="#333333",facecolor="none",lw=.9,ls="--"))
                    ax.set_aspect("equal");ax.set_title(label,fontsize=11)
                    if k==0:ax.set_ylabel("Z (µm)")
                    if i==1:ax.set_xlabel("Y (µm)")
    fig.colorbar(im,ax=axes,label="Signed Ey / own peak",shrink=.78,pad=.03)
    fig.suptitle("Two guided fields in the same finite-height core",weight="bold")
    buffer=io.BytesIO();fig.savefig(buffer,dpi=155,format="png");plt.close(fig);buffer.seek(0)
    source=Image.open(buffer).convert("RGB");source.save(output,format="WEBP",lossless=True,method=6)
    if not np.array_equal(np.asarray(source),np.asarray(Image.open(output).convert("RGB"))):
        raise ValueError("Field image differs from the lossless source pixels.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--mesh",type=int,default=18);a=p.parse_args();plot(a.data,a.output,a.mesh)
