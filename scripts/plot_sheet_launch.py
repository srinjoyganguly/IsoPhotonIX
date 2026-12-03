"""Render measured FDTDX finite-height source reversal at the same snapshot time."""
import argparse
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from scripts.qualify_sheet_sources import load, flux


def plot(data,output):
    fig,ax=plt.subplots(2,2,figsize=(9,5.35),width_ratios=(2.5,1),layout="constrained")
    fig.set_facecolor("white")
    measured=[]
    for name in ("fdtdx-ez","fdtdx-reverse"):
        history,meta=load(data,name)
        with np.load(data/name/"arrays.npz") as a:
            y=int(np.argmin(abs(a["y_um"])))
            measured.append((history,meta,a["x_um"],a["z_um"],a["fields"][2,:,y],a["epsilon"][:,y],float(a["y_um"][y])))
    peak=max(np.max(abs(row[4])) for row in measured)
    ymax=1.13*max(np.max(abs(flux(row[0]))) for row in measured)
    for j,(hist,meta,x,z,field,eps,y) in enumerate(measured):
        direction=("+X","−X")[j]
        panel=ax[j,0]
        im=panel.pcolormesh(x,z,field,shading="nearest",cmap="RdBu_r",vmin=-peak,vmax=peak,rasterized=True)
        panel.contour(x,z,eps,levels=[3.],colors=["#2a3844"],linewidths=.8)
        panel.axvline(0,color="#292931",linestyle=":",linewidth=1)
        panel.set_xlim(-2.4,2.4);panel.set_ylim(-.85,.85)
        panel.set_ylabel("Z (µm)")
        panel.set_title(f"{direction} launch · signed Ez",loc="left",fontsize=11,fontweight="bold")
        panel=ax[j,1]
        net=flux(hist)
        panel.bar([0,1],net,color=["#177e92" if v>=0 else "#ac4d2a" for v in net],width=.54)
        panel.axhline(0,color="#444",linewidth=.7)
        panel.set_ylim(-ymax,ymax)
        panel.set_xticks([0,1],["−1 µm","+1 µm"]);panel.set_ylabel("Local Sx")
        panel.set_title("Receiver flow",loc="left",fontsize=11,fontweight="bold")
        panel.spines[["top","right"]].set_visible(False)
    fig.suptitle("Reversing a finite-height Ez launch",fontsize=15,fontweight="bold")
    ax[1,0].set_xlabel("X (µm)");ax[1,1].set_xlabel("Receiver X coordinate")
    fig.colorbar(im,ax=ax[:,0],location="bottom",shrink=.66,pad=.09,label="Electric field (drive units)")
    png=BytesIO();fig.savefig(png,format="png",dpi=150);plt.close(fig);png.seek(0)
    original=Image.open(png).convert("RGB")
    original.save(output,format="WEBP",lossless=True,method=6)
    if not np.array_equal(np.asarray(original),np.asarray(Image.open(output).convert("RGB"))):
        raise ValueError("Published image differs from the original numerical rendering.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();plot(a.data,a.output)
