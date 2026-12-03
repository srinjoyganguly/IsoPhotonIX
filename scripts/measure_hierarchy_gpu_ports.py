"""Extract traceable transverse Ey cuts from the original NVIDIA frequency-domain monitors."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def trace(root,resolution):
    work=root/f"gpu-r{resolution}"
    plan=json.loads((work/"run.json").read_bytes())
    report=json.loads((work/"report.json").read_bytes())
    if plan["resolution"]!=resolution or plan["device"]!="gpu" or not all(report["sampled_setup_checks"].values()):
        raise ValueError("Port visualization requires the original qualified native board acquisition.")
    names=report["port_order"]
    port={p["name"]:p for p in report["sampled_ports"]}
    grid=np.rint(np.asarray(plan["model"]["cell"])*resolution).astype(int)
    scales=np.zeros(3)
    rows=[]
    refs={}
    for source in names:
        for kind in ("reference","device"):
            key=source+"-"+kind
            archive=work/(key+".npz")
            marker=json.loads((work/(key+".json")).read_bytes())
            if marker["archive_sha256"]!=sha(archive) or not marker["settled"]:
                raise ValueError("The magnitude or sign display requires an intact native field archive.")
            with np.load(archive,allow_pickle=False) as data:
                for out in ([source] if kind=="reference" else names):
                    q=port[out]
                    field=data["phasors_"+out][:,1,0]
                    y=(q["start"][1]+np.arange(field.shape[1])-grid[1]/2)/resolution
                    z=(q["start"][2]+np.arange(field.shape[2])+.5-grid[2]/2)/resolution
                    iz=int(np.flatnonzero(z>=0)[0])
                    cut=field[:,:,iz].astype(np.complex128)
                    if not np.isfinite(cut).all():
                        raise ValueError("Nonfinite native transverse port field.")
                    if kind=="reference":
                        scales=np.maximum(scales,np.max(abs(cut),axis=1))
                        refs[source]=marker["archive_sha256"]
                    else:
                        rows.append(dict(incoming=source,outgoing=out,port_center_y_um=q["actual_y"],x_um=q["actual_x"],
                                         z_um=float(z[iz]),y_um=y.tolist(),native_Ey=cut,archive_sha256=marker["archive_sha256"]))
    if np.any(scales<=0):
        raise ValueError("Straight-reference fields have zero amplitude.")
    for row in rows:
        f=row.pop("native_Ey")/scales[:,None]
        row["Ey_relative"]=np.stack((f.real,f.imag),axis=-1).tolist()
    return dict(schema="isophotonix-measured-gpu-port-cuts-v1",mask_sha256=plan["model"]["physical_provenance"]["mask_sha256"],
                resolution=resolution,wavelength_um=report["wavelength_um"],component="Ey",component_index=1,coordinate_site="Ez Yee site (i,j,k+1/2)",
                native_scaling="FDTDX pulse phasor. Divide all device fields at one wavelength by the same positive peak |Ey| of the four straight input cuts.",
                quantity="Total complex field on the monitor, including both propagation directions.",
                common_reference_peak=scales.tolist(),reference_sha256=refs,ports=names,rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("native",type=Path);p.add_argument("resolution",type=int,choices=(16,20));p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(trace(a.native,a.resolution),allow_nan=False,separators=(",",":"))+"\n")
