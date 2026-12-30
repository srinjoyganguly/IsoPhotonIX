"""Plot the measured irreducible tangential-field mismatch per native Yee cell."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
import numpy as np

from backend.vector_eme_evidence import original_measurement_bytes
from scripts.measure_junction_lower_bound import masks,partition


def plot(raw,records,output):
    study=json.loads((records/"vector-eme-matched-third-r32.json").read_bytes())
    bound=json.loads(original_measurement_bytes(records/"vector-eme-junction-lower-bound.json"))
    checked=next(c for c in bound["cases"] if c["mesh"]==32)
    fields=[[],[]]
    for mode in study["native_modes"]:
        b=mode["binding"]
        p=raw/f"side{b['side']}-mode{b['mode']}"/"fields.npz"
        if sha256(p.read_bytes()).hexdigest()!=mode["arrays_sha256"]:
            raise ValueError("Original transverse field archive changed.")
        with np.load(p,allow_pickle=False) as z:
            g=complex(*mode["phase_gauge"])
            fields[b["side"]].append([v*g for v in (z["E"][1:],z["H"][1:])])
    pieces=[]
    for j in range(2):
        left,right=[np.column_stack([m[j].ravel() for m in side]) for side in fields]
        norm=np.sqrt(np.vdot(left,left).real+np.vdot(right,right).real)
        pieces.append((left/norm,right/norm))
    (el,er),(hl,hr)=pieces
    project=np.block([[el,-er],[-hl,-hr]])
    drives=np.block([[-el,er],[-hl,-hr]])[:,[2,5]]
    amplitudes=np.linalg.lstsq(project,drives,rcond=1e-11)[0]
    residual=project@amplitudes-drives
    n=192;spacing=6/n
    groups=masks(6.,n,.5)
    image=[]
    for j,i in enumerate((2,5)):
        vector=residual[:,j]
        native=checked["physical_inputs"][i]
        if not np.isclose(np.linalg.norm(vector)/np.linalg.norm(drives[:,j]),native["best_possible"],atol=1e-10):
            raise ValueError("Displayed field is inconsistent with the independently recorded bound.")
        region=partition(vector,groups)["by_region"]
        if max(abs(v-native["irreducible_mismatch"]["by_region"][k]) for k,v in region.items())>1e-9:
            raise ValueError("Displayed eigenfield mismatch falls outside the measured physical region.")
        density=(abs(vector.reshape(4,n,n))**2).sum(axis=0)
        image.append(density/(density.sum()*spacing**2))
    fig,axes=plt.subplots(2,2,figsize=(8.8,6.2),layout="constrained",height_ratios=(1.35,1))
    scale=LogNorm(vmin=1e-4,vmax=10**np.ceil(np.log10(max(v.max() for v in image))))
    for j,width in enumerate((500,460)):
        native=checked["physical_inputs"][(2,5)[j]]
        for row,limits in enumerate(((3.,3.),(.62,.37))):
            ax=axes[row,j]
            drawn=ax.imshow(image[j].T,origin="lower",extent=(-3,3,-3,3),interpolation="nearest",
                            cmap="magma",norm=scale,aspect="equal")
            if row==0:
                ax.add_patch(Rectangle((-2.5,-2.5),5,5,fill=False,edgecolor="white",linestyle=":",linewidth=.8))
                ax.set_title(f"{width} nm input · lower bound {native['best_possible']:.3f}")
            else:
                ax.add_patch(Rectangle((-.25,-.11),.5,.22,fill=False,edgecolor="#5ce7eb",linewidth=1.1))
                ax.add_patch(Rectangle((-.23,-.11),.46,.22,fill=False,edgecolor="white",linestyle="--",linewidth=1.1))
            ax.set(xlim=(-limits[0],limits[0]),ylim=(-limits[1],limits[1]),xlabel="y (µm)")
            if j==0:ax.set_ylabel("z (µm)")
    fig.colorbar(drawn,ax=axes,label="Fraction of squared E/H mismatch per µm²",shrink=.84)
    fig.suptitle("Unmatched tangential field at the silicon width step",fontsize=15)
    fig.savefig(output,dpi=145,metadata={"Title":"Measured least-squares residual from native 32-cell/um open modes"})
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for s in ("native_fields","record_folder","output"):parser.add_argument(s,type=Path)
    a=parser.parse_args();plot(a.native_fields,a.record_folder,a.output)
