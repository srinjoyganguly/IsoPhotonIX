"""Plot measured modal convergence, identity and dielectric occupancy for the open silicon guide."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def data(folder,name):
    return json.loads((folder/(name+".json")).read_bytes())


def draw(folder,output):
    tensor=data(folder,"vector-lossy-shared-tensor")["cases"]
    fine=data(folder,"vector-lossy-shared-tensor-refinement")["cases"][1:]
    tracked=data(folder,"vector-lossy-tidy-tracking")["cases"]
    parity=data(folder,"vector-lossy-parity")["cases"]
    neutral=[r for r in tracked if r["grid_offset_cells"]==0 and r["identity_pass"]]
    grids=[r["resolution"] for r in [*tensor,*fine]]
    local_n=[r["real_index"] for r in [*tensor,*fine]]
    native_n=[r["measurements"][0]["native_n"][0] for r in tensor]+[r["native_real_index"] for r in fine]
    local_a=[r["incremental_power_attenuation_per_um"] for r in [*tensor,*fine]]
    native_a=[r["native_incremental_power_attenuation_per_um"] for r in [*tensor,*fine]]
    default_fine=folder/"vector-lossy-default-refinement.json"
    if default_fine.is_file():
        by_grid={r["resolution"]:r for r in neutral}
        for measured in json.loads(default_fine.read_bytes())["cases"]:
            if measured["gates"]["identity"]:
                if measured["resolution"] in by_grid:
                    current=by_grid[measured["resolution"]]
                    if abs(current["real_index"]-measured["external_real_index"])>1e-6:
                        raise ValueError("Identified four-mode and single-mode binary solutions disagree.")
                else:
                    by_grid[measured["resolution"]]=dict(resolution=measured["resolution"],
                        real_index=measured["external_real_index"],incremental_power_attenuation_per_um=measured["external_alpha_per_um"])
        neutral=[by_grid[key] for key in sorted(by_grid)]
    fig,axes=plt.subplots(2,2,figsize=(11.5,7.6),layout="constrained")
    blue,green,red,purple="#30569A","#08735E","#AA4B28","#6D4D88"
    for ax,l,n,field,label in ((axes[0,0],local_n,native_n,"real_index","Real effective index"),
                                (axes[0,1],local_a,native_a,"incremental_power_attenuation_per_um","Incremental power attenuation (µm⁻¹)")):
        ax.plot(grids,n,"-",linewidth=1.25,color=green,marker="o",markersize=8,markerfacecolor="white",label="IsoPhotonIX · subcell tensor")
        ax.scatter(grids,l,color=blue,marker="+",s=50,linewidths=1.2,zorder=4,label="Tidy3D · same tensor")
        ax.plot([r["resolution"] for r in neutral],[r[field] for r in neutral],"--",color=red,marker="D",markersize=4,
                label="Tidy3D · binary, field identified",linewidth=1.0)
        ax.set(xlabel="Transverse cells/µm",ylabel=label,xticks=grids)
    axes[0,0].set_title("Propagation index");axes[0,1].set_title("Material absorption")
    axes[0,0].legend(fontsize=8)
    offset=sorted((r for r in tracked if r["resolution"]==40),key=lambda g:g["grid_offset_cells"])
    verified=sorted(parity,key=lambda g:g["grid_offset_cells"])
    x=np.array([r["grid_offset_cells"] for r in offset])
    if not np.array_equal(x,[r["grid_offset_cells"] for r in verified]):
        raise ValueError("Mirror and full-domain offset measurements are mismatched.")
    def scores(rows):
        return [r["measurements"][0]["overlaps"][r["measurements"][0]["selected_candidate"]] for r in rows]
    ax=axes[1,0]
    ax.plot(x,scores(offset),color=red,marker="D",linestyle="--",label="Four modes · high-index shift")
    ax.plot(x,scores(verified),color=blue,marker="o",label="Three modes · physical mirror symmetry")
    ax.axhline(.95,color="#72767A",lw=1,ls=":",label="Field-identity threshold")
    ax.set(title="Mode identification at 40 cells/µm",xticks=x,xlabel="Offset of interface grid lines (cells)",
           ylabel="Tangential E/H overlap",ylim=(-.06,1.08))
    ax.legend(loc="center",fontsize=8)
    ax=axes[1,1]
    for comp,style,color in (("Ex","s-",blue),("Ey","o--",purple),("Ez","D-.",red)):
        a=[r["measurements"][0]["material_grid"][comp]["area_um2"] for r in offset]
        ax.plot(x,a,style,color=color,markersize=5,label=comp)
    ax.axhline(.5*.22,color=green,lw=1.2,ls=":",label="Physical 0.110 µm²")
    ax.set(title="Dielectric area sampled by local Tidy3D",xticks=x,xlabel="Offset of interface grid lines (cells)",
           ylabel="Integrated silicon sites (µm²)")
    ax.legend(fontsize=8,ncol=2)
    for ax in axes.flat:
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",color="#D6DBDE",linewidth=.65);ax.set_axisbelow(True)
    fig.suptitle("Open 500 × 220 nm silicon guide in oxide at 1.55 µm",fontsize=16)
    fig.savefig(output,dpi=165);plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports",type=Path);parser.add_argument("output",type=Path);args=parser.parse_args()
    draw(args.reports,args.output)
