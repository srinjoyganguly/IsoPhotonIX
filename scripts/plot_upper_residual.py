"""Display actual complex field residual magnitudes in the registered east and west aperture."""
import argparse
import json
from pathlib import Path

import numpy as np
from scripts.loaded_ring_x_registration import digest


def render(receipt,data,output,manifest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image
    r=json.loads(receipt.read_bytes());file=data/r["peak_actual_fields"]["path"]
    if digest(file)!=r["peak_actual_fields"]["sha256"]:raise ValueError("Field archive mismatch.")
    rows=[];stats=r["fractions_at_local_peak"]
    with np.load(file,allow_pickle=False) as a:
        for group,sel in (("E",slice(0,2)),("H",slice(2,4))):
            for s in ("east","west"):
                key="dual-notch-left_"+s;target=a[key+"_native"][sel];fit=a[key+"_fitted"][sel]
                error=np.linalg.norm(target-fit,axis=0)/np.max(np.linalg.norm(target,axis=0))
                rows.append((group,s,a[key+"_x_um"],a[key+"_z_um"],error))
    fig,axes=plt.subplots(2,2,figsize=(8.9,6.8),layout="constrained",sharex=True,sharey=True)
    fig.suptitle("Where the two traveling fields miss the independent drive",fontsize=14.5,weight="semibold")
    vmax=max(np.max(v[-1]) for v in rows)
    for ax,(g,s,x,z,error) in zip(axes.ravel(),rows):
        sign=1 if s=="east" else -1
        radial=sign*x-3.1
        if radial[0]>radial[-1]:radial=radial[::-1];error=error[::-1]
        m=ax.imshow(error.T,origin="lower",interpolation="nearest",vmin=0,vmax=vmax,cmap="magma",
            extent=[radial[0]-.025,radial[-1]+.025,z[0]-.025,z[-1]+.025])
        ax.add_patch(Rectangle((-.2,-.09),.4,.18,fill=False,ec="white",lw=.9))
        profile=stats["dual-notch-left/"+s]["groups"][g]
        ax.set_title(f"{s.capitalize()} tangent · {g} residual {100*profile['relative_norm']:.1f}%",fontsize=10.5)
        ax.set_xticks([-.8,-.4,0,.4,.8]);ax.set_yticks([-.8,-.4,0,.4,.8])
    for ax in axes[-1]:ax.set_xlabel("Radial offset from guide center (µm)")
    for ax in axes[:,0]:ax.set_ylabel("Height z (µm)")
    cb=fig.colorbar(m,ax=axes.ravel().tolist(),shrink=.89)
    cb.set_label("Residual magnitude / measured group peak")
    fig.get_layout_engine().set(h_pad=.04,w_pad=.04)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=165,metadata={"Title":"Native tangent field residuals at 1545.675 nm"});plt.close(fig)
    if manifest:
        with Image.open(output) as im:im.verify()
        with Image.open(output) as im:size=list(im.size)
        manifest.write_text(json.dumps(dict(local_path=str(output),dimensions=size,bytes=output.stat().st_size,
            receipt_sha256=digest(receipt),native_maps_sha256=digest(file),source_sha256=digest(Path(__file__)),
            sha256=digest(output),matplotlib=matplotlib.__version__,
            meaning="Outlines mark the true 0.40 by 0.18 micrometre core. Each panel shows the residual normalized by the maximum measured E or H magnitude on its own plane, with shared colour limits. Integrated fractions are provided separately."),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("receipt","data","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--manifest",type=Path)
    a=p.parse_args();render(a.receipt,a.data,a.output,a.manifest)
