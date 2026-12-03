"""Measure old/new circumferential matrix elements on exactly certified finite-height ring links."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from scripts.check_ring_wall_angular import ORDERS, WIDTHS, assemble, proxy
from scripts.loaded_ring_x_registration import ROOT,digest

FROZEN_REDUCTION = """
from pathlib import Path
import json,sys
import numpy as np
from scripts.calibrate_loaded_ring3d import disk_fractions,fingerprint,lateral_fraction,permittivity
from scripts.reciprocal_ring_wall import reciprocal_links
from scripts.ring_wall_tensor import wall_inverse
from scripts.ring_vertical_device import cfg
data=Path(sys.argv[1]);dest=Path(sys.argv[2])
cert=json.loads((data/"certificate.json").read_bytes())
g=cfg("plus-half",.5)["geometry"];h=1/g["resolution"];nx,ny,nz=g["shape"]
z=(np.arange(nz)-nz/2-g["vertical_center_shift_cells"])*h
weight=np.exp(-(z/.09)**2)
reduce=lambda a:np.einsum("...z,z->...",a,weight,optimize=False,dtype=np.float64)
a=wall_inverse(g,False,disk_fractions,lateral_fraction,permittivity)
ref=wall_inverse(g,True,disk_fractions,lateral_fraction,permittivity)
old,_=reciprocal_links(a,1/g["silicon_index"]**2,1.)
x=cert["cases"]["plus-half"]["0.5"];op=x["operator"]
with np.load(data/"wall/r20-x0.5-z0.5.npz",allow_pickle=False) as f:new=f["links"]
if (fingerprint(old)!=op["original_links_sha256"] or fingerprint(new)!=op["new_links_sha256"] or
    fingerprint(a)!=x["material_sha256"] or fingerprint(ref)!=cert["cases"]["bottom-reference"]["0.5"]["material_sha256"]):
    raise ValueError("The native annular material or reference is mismatched.")
np.savez(dest,dx=reduce(a[0])-reduce(ref[0]),dy=reduce(a[4])-reduce(ref[4]),old=reduce(old),new=reduce(new),
    x=(np.arange(nx)-nx/2-g["ring_x_shift_cells"])*h,y=(np.arange(ny)-ny/2)*h,radius=g["radius_um"],h=h)
"""


def run(data):
    data=data.resolve()
    cert=json.loads((data/"certificate.json").read_bytes())
    with TemporaryDirectory(prefix="angular-",dir=data) as temp:
        target=Path(temp)/"reduction.npz"
        env=dict(os.environ,PYTHONPATH=str(data/"frozen"))
        subprocess.run([sys.executable,"-c",FROZEN_REDUCTION,str(data),str(target)],cwd=data/"frozen",env=env,check=True)
        with np.load(target,allow_pickle=False) as f:
            dx,dy,x,y,old,new=(f[k] for k in ("dx","dy","x","y","old","new"))
            radius=float(f["radius"]);h=float(f["h"])
    ops=[assemble(dx,dy,k) for k in (old,new)]
    rows={}
    for sigma in WIDTHS:
        for m in ORDERS:
            receipt={}
            for k,links,op in zip(("parent","candidate"),(old,new),ops,strict=True):
                eta,err,scale=proxy(dx,dy,links,op,x,y,h,radius,sigma,m)
                receipt[k]=dict(normalized_counter_element_re_im=[float(eta.real),float(eta.imag)],magnitude=float(abs(eta)),
                    signed_coelement=scale,independent_sparse_residual=err)
                if err>1e-11:raise ValueError("Sparse and direct quadratic forms disagree.")
            baseline=receipt["parent"]["magnitude"]
            receipt["amplitude_ratio"]=receipt["candidate"]["magnitude"]/baseline if baseline>1e-8 else None
            receipt["squared_ratio"]=receipt["amplitude_ratio"]**2 if receipt["amplitude_ratio"] is not None else None
            rows[f"m{m}-sigma{sigma}"]=receipt
    return dict(protocol_sha256=digest(ROOT/"docs/verification/ring-matched-wall-harmonics-protocol.json"),
        source_sha256=digest(Path(__file__)),certificate_sha256=digest(data/"certificate.json"),
        native_link_sha256=cert["cases"]["plus-half"]["0.5"]["new_links_sha256"],angular_trials=rows,
        scope="Static matrix element of trial radial displacement fields. All four linked edges and the true z placement are included. The trial shape has no mode-dependent bend loss, radiation, bus excitation or physical cavity round-trip phase.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.data),indent=2,allow_nan=False)+"\n")
