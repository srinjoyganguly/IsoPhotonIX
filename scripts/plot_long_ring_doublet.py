"""Render the actual native drop spectrum and independently recovered signed interior residues."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def plot(data,report,output):
    proof=json.loads(report.read_bytes())
    with np.load(data/"z-registered-spectra.npz",allow_pickle=False) as a:
        lam=a["wavelength_um"]*1000;power=abs(a["common_s"][-1,:,2])**2;valid=a["native_power_mask"][:,2]
    win=(lam>=1549.7)&(lam<=1553.7)&valid
    fig,ax=plt.subplots(1,2,figsize=(9.3,3.8),gridspec_kw={"width_ratios":[1.2,1]},layout="constrained")
    ax[0].plot(lam[win],power[win],".-",c="#27313c",label="Measured drop",lw=1.7,ms=4)
    colors=["#057f8c","#b34e28"]
    marks=["o","s"]
    for i,(branch,color,marker) in enumerate(zip(proof["conditioned_pair_branches"],colors,marks)):
        a,b=branch["wavelength_range_nm"]
        ax[0].axvline(.5*(a+b),c=color,ls="--",lw=1.5,label=f"Temporal branch {i+1}")
        ax[0].axvspan(a,b,color=color,alpha=.25)
        angles=branch["circular_mean_phase_relative_to_drop_rad"][:3]
        ranges=branch["relative_signed_phase_spread_rad"][:3]
        for j,(angle,spread) in enumerate(zip(angles,ranges)):
            pos=j+.10*(2*i-1)
            if angle is None:
                ax[1].plot(pos,-3.5,marker="x",ms=8,c=color,clip_on=False)
            else:
                ax[1].errorbar(pos,angle,yerr=spread,fmt=marker,c=color,ms=7,capsize=3)
    ax[0].set(xlabel="Vacuum wavelength (nm)",ylabel="Drop power",ylim=(0,.74),title="Frequency-domain measurement")
    ax[0].legend(frameon=False,fontsize=8,loc="lower left")
    positions=np.round(np.degrees(proof["ring_Hz_angles_rad"])).astype(int)
    ax[1].set_xticks(np.arange(3),[f"{d}°" for d in positions]);ax[1].set_xlim(-.5,2.5)
    ax[1].set_yticks([-np.pi,0,np.pi],["−π","0","+π"])
    ax[1].set(xlabel="Azimuth of interior Hz receiver",ylabel="Phase relative to drop (rad)",ylim=(-3.82,3.6),
              title="Signed temporal residues")
    ax[1].text(.5,-3.48,"×  below sensitivity",ha="center",va="center",fontsize=8,color="#71402d")
    for panel in ax:
        panel.spines[["top","right"]].set_visible(False);panel.grid(axis="y",alpha=.17)
    fig.suptitle("Two temporal ring resonances share one broad drop peak",fontweight="bold")
    buf=BytesIO();fig.savefig(buf,format="png",dpi=155);plt.close(fig);buf.seek(0)
    rgb=Image.open(buf).convert("RGB");rgb.save(output,format="WEBP",lossless=True,method=6)
    if not np.array_equal(np.asarray(rgb),np.asarray(Image.open(output).convert("RGB"))):
        raise ValueError("The source numerical plot changed during encoding.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","report","output"):p.add_argument(name,type=Path)
    a=p.parse_args();plot(a.data,a.report,a.output)
