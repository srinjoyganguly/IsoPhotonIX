"""Render measured signed Ey fields through a TIR interface and a finite tunnelling barrier."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from backend.fdfd_results import read_arrays


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(receipt,data,output,manifest=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    paper=json.loads(receipt.read_bytes());rows=paper["results"]
    chosen=[r for r in rows if r["case"] in ("TIR","tunnelling") and r["angle_deg"]==41 and r["nx"]==128]
    if len(chosen)!=2:raise ValueError("Both signed +41 degree native fine-grid fields are required.")
    fig=plt.figure(figsize=(12.1,4.8),layout="constrained")
    grid=fig.add_gridspec(2,3,width_ratios=[1,1,1.05],height_ratios=[1,.08])
    fig.suptitle("An evanescent field can persist while normal power vanishes",x=.025,ha="left",fontsize=16,weight="semibold")
    fields=[fig.add_subplot(grid[0,j]) for j in (0,1)];mappable=None
    for ax,case in zip(fields,chosen):
        kind=case["case"]
        folder=data/(kind+"-plus-128")
        meta=json.loads((folder/"metadata.json").read_bytes())
        if meta["array_sha256"]!=case["sha256"]:raise ValueError("The field archive does not belong to the audited acquisition.")
        a=read_arrays(folder,meta["config"],meta)
        dx,dz=1000*(a["x_um"][1]-a["x_um"][0]),1000*(a["depth_um"][1]-a["depth_um"][0])
        x=1000*a["x_um"];z=1000*a["depth_um"]
        mappable=ax.imshow(a["grid_field"][0,1:-1].real,aspect="auto",origin="upper",interpolation="nearest",
             extent=(x[0]-dx/2,x[-1]+dx/2,z[-1]+dz/2,z[0]-dz/2),vmin=-2,vmax=2,cmap="RdBu_r")
        title="Total internal reflection" if kind=="TIR" else "Frustrated total internal reflection"
        ax.set_title(title,fontsize=11,weight="semibold")
        material="n = 2.25 before interface" if kind=="TIR" else "n = 1 barrier between n = 2.25"
        ax.text(.025,.965,material,transform=ax.transAxes,va="top",fontsize=8,color="#13262D",
                bbox=dict(facecolor="white",edgecolor="none",alpha=.90,pad=2.5))
        ax.set_xlabel("Lateral position x (nm)")
        ax.set_ylabel("Depth into finite layer (nm)")
        ax.text(.025,.025,f"R = {100*case['R']:.2f}%   T = {100*case['T']:.2f}%",transform=ax.transAxes,
                fontsize=9,color="#13262D",bbox=dict(facecolor="white",edgecolor="none",alpha=.93,pad=3))
    cb=fig.colorbar(mappable,cax=fig.add_subplot(grid[1,:2]),orientation="horizontal")
    cb.set_label("Real electric field Ey / incident Ey at the front face",fontsize=9)
    ax=fig.add_subplot(grid[0,2])
    for kind,label,color,shape in [("TIR","Single reflecting interface","#007C87","o"),("tunnelling","Finite dielectric barrier","#B35A29","s")]:
        seq=sorted((r for r in rows if r["case"]==kind and r["angle_deg"]==41),key=lambda r:r["nx"])
        ax.plot([r["nx"] for r in seq],[r["continuum_complex_error"] for r in seq],color=color,marker=shape,lw=1.8,label=label)
    ax.set_yscale("log");ax.set_xscale("log",base=2)
    ax.set_xticks([32,64,128],labels=["32","64","128"])
    ax.set(xlabel="Cells per lateral period",ylabel="Largest complex-amplitude error")
    ax.set_title("Convergence to continuum TE",fontsize=11,weight="semibold")
    ax.grid(axis="y",alpha=.20);ax.legend(fontsize=8,loc="upper right",frameon=False);ax.spines[["top","right"]].set_visible(False)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=165,metadata={"Title":"IsoPhotonIX total internal reflection and finite barrier"});plt.close(fig)
    if manifest:
        from PIL import Image
        with Image.open(output) as im:im.verify()
        with Image.open(output) as im:size=list(im.size)
        manifest.write_text(json.dumps({"source_sha256":sha(Path(__file__)),"receipt_sha256":sha(receipt),
            "local_path":str(output),"sha256":sha(output),"bytes":output.stat().st_size,"dimensions":size,
            "native_field_sha256":[r["sha256"] for r in chosen],"matplotlib":matplotlib.__version__},indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("receipt","data","output"):p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--manifest",type=Path)
    args=p.parse_args();render(args.receipt,args.data,args.output,args.manifest)
