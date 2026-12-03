"""Plot two actual native ring spectra and their absolute published comparison without aligning peaks."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.loaded_ring_x_registration import ROOT,digest
from scripts.loaded_ring_x_spectra import CHANNELS,WAVES,extract,native,straight


def plot(original,translated,receipt,output):
    evidence=json.loads(receipt.read_bytes())
    lower=native(original,24,"bottom-reference");upper=native(original,24,"top-reference")
    old=extract(native(original,24,"plus-half"),straight(lower),straight(upper))
    path=translated/"z-registered-spectra.npz"
    if digest(path)!=evidence["dense_local_spectra_sha256"]:raise ValueError("New spectrum is not bound to its receipt.")
    with np.load(path,allow_pickle=False) as z:
        w=z["wavelength_um"]*1000
        if not np.array_equal(z["wavelength_um"],WAVES):raise ValueError("Different spectral samples.")
        power=abs(z["native_s"][-1,:,2])**2;mask=z["native_power_mask"][:,2]
    c=evidence["central"];reference=1000*c["published_um"]
    fig,(ax,b)=plt.subplots(1,2,figsize=(10.8,4.45),gridspec_kw={"width_ratios":[1.55,1]},layout="constrained")
    brown="#945339";teal="#007a7c"
    for y,valid,color,label in ((old["power"][-1,:,2],old["power_valid"][:,2],brown,"Original vertical mesh origin"),
                                (power,mask,teal,"Half-cell vertical registration")):
        ax.plot(w,np.where(valid,y,np.nan),color=color,lw=2.15,label=label)
    ax.scatter([reference],[c["published_power"]],marker="D",s=42,edgecolor="white",linewidth=.7,
               color="#262a38",zorder=5,label="Published Ansys central peak")
    ax.set(xlim=(1538,1559),ylim=(0,1.02),xlabel="Vacuum wavelength (nm)",ylabel="Drop-port power fraction",
           title="Central resonance at its measured wavelength")
    ax.legend(frameon=False,fontsize=8.3);ax.grid(alpha=.17)
    oldch=evidence["previous_fixed_mode"];cur=evidence["commercial_fixed_mode"]
    x=np.arange(4)
    for off,rows,color,label in ((-.18,oldch,brown,"Original"),(.18,cur,teal,"Half-cell")):
        b.bar(x+off,100*np.array([rows[k]["mean_abs_power_residual"] for k in CHANNELS]),width=.34,color=color,label=label)
    b.set_xticks(x,["Reflection","Through","Drop","Add-side"],rotation=18)
    b.set(ylabel="Mean |power residual| (percentage points)",title="Power errors across eligible bins")
    b.grid(axis="y",alpha=.17);b.legend(frameon=False,fontsize=8.3)
    for a in (ax,b):
        a.spines[["top","right"]].set_visible(False)
    fig.savefig(output,dpi=170,metadata={"Title":"Matched 3D ring vertical registration and native four-port comparison"})
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("original",type=Path);p.add_argument("translated",type=Path)
    p.add_argument("receipt",type=Path);p.add_argument("output",type=Path);a=p.parse_args();plot(a.original,a.translated,a.receipt,a.output)
