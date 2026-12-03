"""Plot independently measured finite-height step errors using the compact public receipts."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path):
    return json.loads(path.read_bytes())


def native(receipt,pol,mesh,direction):
    group=next(row for row in receipt["native"] if (row["mesh"],row["span_um"],row["polarization"])==(mesh,3.,pol))
    return group["step"][direction]


def comparison(receipt,pol,mesh,direction):
    width=500 if direction==0 else 460
    return next(row for row in receipt["comparison"] if (row["mesh"],row["polarization"],row["widths_nm"][0])==(mesh,pol,width))


def draw(first,matched,open_data,output):
    if first["pending_groups"] or matched["pending_groups"]:raise ValueError("Complete both registered periodic campaigns before generating the comparison.")
    cases=[(r,d) for r in (24,32) for d in (0,1)];ticks=np.arange(4)
    labels=["24\n500→460","24\n460→500","32\n500→460","32\n460→500"]
    colors={"EME":"#6B4E9A","matched":"#086F68","block":"#A44E16"}
    fig,axes=plt.subplots(2,2,figsize=(11.1,7.6),constrained_layout=True)
    for pol,ax in zip(("TE","TM"),axes[0]):
        original=[native(first,pol,*c)["native_MPB_R"] for c in cases]
        corrected=[native(matched,pol,*c)["native_MPB_R"] for c in cases]
        basis=[abs(complex(*comparison(matched,pol,*c)["EME_plane_r"]))**2 for c in cases]
        ax.scatter(ticks-.16,original,marker="x",s=47,lw=1.8,color=colors["block"],label="Meep · prism/block")
        ax.scatter(ticks,corrected,marker="o",s=37,color=colors["matched"],label="Meep · matched material")
        ax.scatter(ticks+.16,basis,marker="D",s=32,color=colors["EME"],label="EME · 64 retained modes")
        ax.set(yscale="log",xticks=ticks,xticklabels=labels,ylabel="Same-mode reflected power",title=f"Quasi-{pol} reflection")
        ax.set_xlabel("Cells/µm and incident → exit width (nm)")
    axes[0,0].legend(loc="lower right",fontsize=8)
    phase=axes[1,0]
    for offset,pol,field,color,label,hatch in ((-.27,"TE","through_phase_rad","#186657","TE · ports",""),(-.09,"TE","junction_phase_rad","#76AC9F","TE · junction","//"),
          (.09,"TM","through_phase_rad","#66487A","TM · ports",""),(.27,"TM","junction_phase_rad","#B79BBD","TM · junction","//")):
        phase.bar(ticks+offset,[comparison(matched,pol,*c)[field] for c in cases],width=.17,color=color,label=label,hatch=hatch)
    phase.axhline(.08,color="#474747",linestyle=":",linewidth=1.2,label="Port phase criterion")
    phase.set(xticks=ticks,xticklabels=labels,ylabel="Absolute phase difference (rad)",title="Meep–EME transmission phase")
    phase.legend(fontsize=7.5,ncol=2)
    ap=axes[1,1]
    for group in open_data["polarizations"]:
        pol=group["polarization"];color=colors["matched"] if pol=="TE" else colors["EME"]
        for direction in (0,1):
            size=[a["aperture_um"] for a in group["apertures"]]
            value=[a["native"]["step"][direction]["native_MPB_R"] for a in group["apertures"]]
            label=f"{pol} · "+("500→460" if direction==0 else "460→500")
            ap.plot(size,value,marker=("o","s")[direction],linestyle=("-","--")[direction],color=color,label=label)
    ap.set(yscale="log",xticks=[3,4,5],xlabel="Square monitor side (µm)",ylabel="Same-mode reflected power",
           title="Open 6 µm cell · aperture sensitivity")
    ap.legend(fontsize=8,ncol=2)
    for ax in axes.flat:
        ax.set_axisbelow(True);ax.grid(axis="y",color="#D6DADC",linewidth=.6);ax.spines[["right","top"]].set_visible(False)
    fig.suptitle("Finite-height silicon step at 1.55 µm",fontsize=16)
    fig.savefig(output,dpi=165);plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("original",type=Path);p.add_argument("matched",type=Path)
    p.add_argument("open",type=Path);p.add_argument("output",type=Path);s=p.parse_args()
    draw(load(s.original),load(s.matched),load(s.open),s.output)
