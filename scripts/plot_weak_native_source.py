"""Show actual signed Meep/MPB and FDTD fields with the finer weak-source cutoff comparison."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from analyze_third_meep_straight import joint
from check_third_meep_source import external,digest


def signed_map(fields, y, weights, original):
    reference=external(original,.5,y)[2]
    anchor=np.vdot(joint(reference,weights),joint(fields,weights))
    ey=fields[0]*np.exp(-1j*np.angle(anchor))
    return ey.real/abs(ey).max()


def figure(raw,source,original,refinement,output):
    static=source/"w500"
    basis=json.loads((static/"source.json").read_bytes())
    if basis["fields_sha256"]!=digest(static/"native-source.npz"):raise ValueError("Original independent source fields changed.")
    selected,=[c for c in basis["candidates"] if c["admitted"]]
    with np.load(static/"native-source.npz",allow_pickle=False) as a:
        y=a["y_um"];field=a["Ey_Ez_Hy_Hz"][selected["band"]-1]
        source_map=signed_map(field,y,np.ones((len(y),len(y))),original)
    native=raw/"THIRD-500-500";m=json.loads((native/"receipt.json").read_bytes());cut=native/"aperture-5.npz"
    if m["artifacts"][cut.name]!=digest(cut):raise ValueError("Propagated native fields changed.")
    with np.load(cut,allow_pickle=False) as a:
        v=a["y"];measured=signed_map(a["fields"][-1,-1],v,a["weights"],original)
    mesh=json.loads(refinement.read_bytes())
    fig=plt.figure(figsize=(12.85,4.45))
    grid=fig.add_gridspec(1,4,left=.065,right=.925,bottom=.22,top=.78,width_ratios=[1,1,.04,1.28],wspace=.27)
    a,b,cbar,d=[fig.add_subplot(grid[0,i]) for i in range(4)]
    for ax,axis,field_map,title in ((a,y,source_map,"Native MPB source field"),(b,v,measured,"Propagated Meep field")):
        im=ax.pcolormesh(axis,axis,field_map.T,cmap="RdBu_r",shading="auto",vmin=-1,vmax=1,rasterized=True)
        ax.add_patch(Rectangle((-.25,-.11),.5,.22,edgecolor="#292328",facecolor="none",linewidth=.85))
        ax.set(xlim=(-1.8,1.8),ylim=(-1.65,1.65),xlabel="y (µm)",title=title,aspect="equal",xticks=[-1,0,1],yticks=[-1,0,1])
        ax.title.set_fontsize(10.7);ax.tick_params(labelsize=8)
    a.set_ylabel("z (µm)");b.tick_params(labelleft=False)
    cb=fig.colorbar(im,cax=cbar,ticks=[-1,0,1]);cb.ax.tick_params(labelsize=7.5);cb.ax.set_ylabel("Relative Re(Eᵧ)",fontsize=8.1,labelpad=1)
    for aperture,color,mark in ((5.,"#267a8b","o"),(6.5,"#965535","s")):
        rows=sorted((r for r in mesh["cases"] if r["width_nm"]==460 and r["aperture_um"]==aperture),key=lambda r:r["mesh"])
        d.plot([r["mesh"] for r in rows],[1000*r["light_line_surplus"] for r in rows],linewidth=1.45,marker=mark,color=color,label=f"{aperture:g} µm aperture")
    d.axhline(0,color="#566577",linestyle="--",linewidth=.9)
    d.set(title="460 nm guide cutoff",xlabel="Material resolution (cells/µm)",ylabel="Index above silica (× 10⁻³)",xticks=[24,32],xlim=(23.2,32.8))
    d.yaxis.set_label_position("right");d.yaxis.tick_right();d.spines[["top","left"]].set_visible(False)
    d.legend(loc="lower right",fontsize=8,frameon=False);d.tick_params(labelsize=8);d.grid(axis="y",color="#d2d8dc",linewidth=.5)
    fig.suptitle("Launching the weak third mode of a finite silicon guide",ha="left",x=.065,y=.97,fontsize=16.5,fontweight="semibold")
    fig.text(.065,.853,"500 nm terminal  •  1550 nm wavelength  •  independent native source and measured Fourier field",fontsize=9.5,color="#40556b")
    fig.text(.065,.083,"Field panels use the same E/H-defined phase reference and each field's peak |Eᵧ|. The outline marks the 500 × 220 nm silicon core. The propagated field is at x = +1.25 µm.",
             fontsize=8,color="#40556b")
    fig.text(.065,.041,"Right shows the separately measured 460 nm source. Points above zero lie above the silica light line. Launch purity and junction continuity have separate measured criteria.",
             fontsize=8,color="#40556b")
    fig.savefig(output,dpi=165,facecolor="white",metadata={"Software":"IsoPhotonIX"});plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","source","original","refinement","output"):p.add_argument(name,type=Path)
    a=p.parse_args();figure(a.raw,a.source,a.original,a.refinement,a.output)
