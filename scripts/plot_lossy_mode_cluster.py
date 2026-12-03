"""Plot six independently recorded lossless guide fields on their common physical aperture."""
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
from check_open_lossy_tidy import POINTS,native,overlap,sha


def read_fields(folder):
    marker=json.loads((folder/"receipt.json").read_bytes())
    path=folder/"fields.npz"
    if marker["fields_sha256"]!=sha(path):
        raise ValueError("The acquired local mode field file changed.")
    with np.load(path,allow_pickle=False) as source:
        if not (np.array_equal(source["y_um"],POINTS[:,0,0]) and np.array_equal(source["z_um"],POINTS[0,:,1])):
            raise ValueError("All maps must use the original physical y/z sites.")
        return source["tangential_EH"],marker


def plot(guide,tracked,single,output):
    _,target,target_digest=native(guide,40,0.)
    modes,measured=read_fields(tracked/"r80-offset0.0-k0.0")
    independent,single_measurement=read_fields(single/"r80-w3.0-k0.0")
    if measured["native_tracking_source_sha256"]!=target_digest:
        raise ValueError("The independent native guide is not the original field-identity reference.")
    overlaps=[overlap(mode,target) for mode in modes]
    if not np.allclose(overlaps,measured["overlaps"],rtol=0,atol=1e-12):
        raise ValueError("The four recorded E/H overlaps differ from the maps.")
    fields=[target,independent,*modes]
    labels=["IsoPhotonIX target · 40 cells/µm","Tidy3D · target index 1.80",
            *[f"Tidy3D · high-shift mode {i+1}" for i in range(len(modes))]]
    captions=["Native tracking reference",f"E/H overlap {overlap(independent,target):.5f}",
              *[f"E/H overlap {score:.5f}" for score in overlaps]]
    figure,axes=plt.subplots(2,3,figsize=(9.5,5.25),sharex=True,sharey=True,layout="constrained")
    core=(abs(POINTS[:,:,0])<=.25)&(abs(POINTS[:,:,1])<=.11)
    sampled_core=[]
    for ax,field,label,caption in zip(axes.flat,fields,labels,captions):
        intensity=np.sum(abs(field[:2])**2,axis=0)
        peak=np.unravel_index(np.argmax(intensity),intensity.shape)
        sampled_core.append(dict(field=label,peak_yz_um=POINTS[peak].tolist(),
                                 core_peak_relative_db=float(10*np.log10(intensity[core].max()/intensity.max()))))
        relative=10*np.log10(np.maximum(intensity/intensity.max(),1e-4))
        image=ax.pcolormesh(POINTS[:,:,0],POINTS[:,:,1],relative,shading="nearest",cmap="inferno",
                            vmin=-40,vmax=0,rasterized=True)
        ax.add_patch(Rectangle((-.25,-.11),.5,.22,fill=False,edgecolor="#15D7CF",linewidth=.8))
        ax.set(aspect="equal",xlim=(-1,1),ylim=(-.6,.6),xticks=[-1,-.5,0,.5,1],yticks=[-.5,0,.5])
        ax.set_title(label+"\n"+caption,fontsize=10)
    for ax in axes[-1]:ax.set_xlabel("y (µm)")
    for ax in axes[:,0]:ax.set_ylabel("z (µm)")
    figure.colorbar(image,ax=list(axes.flat),label="Transverse electric intensity (dB relative to each map's peak)",shrink=.90)
    figure.suptitle("Lossless 500 × 220 nm silicon guide in oxide at 1.55 µm",fontsize=14)
    pixels=io.BytesIO();figure.savefig(pixels,format="png",dpi=132);plt.close(figure);pixels.seek(0)
    with Image.open(pixels) as original:
        original.convert("RGB").save(output,format="WEBP",lossless=True,method=6)
    return {"native":target_digest,"single":single_measurement["fields_sha256"],"cluster":measured["fields_sha256"],"aperture_peaks":sampled_core}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("guide","tracked","single","output"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    print(plot(args.guide,args.tracked,args.single,args.output))
