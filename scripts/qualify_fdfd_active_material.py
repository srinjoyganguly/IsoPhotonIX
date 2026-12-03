"""Verify that exact zero-width materials have no influence on real homogeneous-cell scattering."""
import argparse
import json
from pathlib import Path
import numpy as np

from backend.fdfd_geometry import native_cell
from backend.fdfd_results import acquire,read_arrays
from scripts.audit_fdfd_evanescent import config


def setup(fill, ridge, groove, center=0.):
    cfg = config((2.25,2.25,1.),32,30.)
    cfg["layers"][0].update(fill=float(fill),ridge_index=ridge,groove_index=groove,centre_fraction=center)
    return cfg


def run(data, output, acquire_native):
    data.mkdir(parents=True,exist_ok=True)
    baseline = None
    rows = []
    for name,config in (("empty-control",setup(0,2.25,2.25,.37)),
                        ("empty-ridge",setup(0,8.,2.25,.37)),
                        ("full-control",setup(1,2.25,2.25,-.37)),
                        ("full-ridge",setup(1,2.25,8.,-.37))):
        folder = data/name
        if acquire_native:
            folder.mkdir(exist_ok=False)
            meta = acquire(config,folder)
            (folder/"metadata.json").write_text(json.dumps({**meta,"config":config},allow_nan=False))
        meta = json.loads((folder/"metadata.json").read_text())
        arrays = read_arrays(folder,config,meta)
        if baseline is None:
            baseline=arrays
        same = {key: v.tobytes()==baseline[key].tobytes() for key,v in arrays.items()}
        assert bool(arrays["valid_bin"][0]) and all(same.values()) and float(arrays["power_r"].sum())>0.1
        rows.append({"case":name,"native_seconds":meta["total_seconds"],"array_sha256":meta["array_sha256"],
                     "single_material_arrays_identical":all(same.values()),"reflectance":float(arrays["power_r"].sum())})
    controls = {"nonzero-ridge":setup(np.nextafter(0.,1.),8.,2.25),
                "nonzero-groove":setup(np.nextafter(1.,0.),2.25,8.),
                "top":{**setup(0,2.25,2.25),"top_index":8.},"bottom":{**setup(1,2.25,2.25),"bottom_index":8.},
                "invalid-dormant-index":setup(0,9.,2.25)}
    rejected = {}
    for name,config in controls.items():
        try:native_cell(config)
        except ValueError as e:rejected[name]=str(e)
        else:raise AssertionError("Invalid case admitted: "+name)
    out={"protocol":"docs/verification/fdfd-active-material-protocol.json","before_fix":"Both exact endpoints with a dormant index of 8 were rejected for underresolution on the same 32-cell physical control.",
         "after_fix":rows,"rejects":rejected,"raw":str(data),
         "matched_arrays":sorted(baseline),"CPU_s":sum(v["native_seconds"] for v in rows)}
    output.write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--acquire",action="store_true")
    a=parser.parse_args();run(a.data,a.output,a.acquire)
