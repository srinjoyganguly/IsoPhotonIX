"""Check the actual 3D native taper grids, physical ports and exact unetched silicon volume."""
import argparse
import gc
import json
from pathlib import Path

import numpy as np

from scripts.calibrate_finite_grating import settings
from scripts.finite_grating_metric_grid import area_fractions, mesh
from scripts.measure_finite_metric import array_sha, make,sha
from scripts.metric_taper_refinement import physical_grid, STUDY, PROTOCOL


def volume(x,y):
    a,b=area_fractions(settings("tidy3d",12),x[:-1],x[1:],y[:-1],y[1:])
    weights=np.diff(x)[:,None]*np.diff(y)[None,:]
    return np.array([(v*weights).sum() for v in (a,b)])


def geometry():
    x,y,_=mesh(20)
    changed=physical_grid(x)
    lo,hi=(int(np.argmin(abs(x-v))) for v in (-49.6,-9.5))
    for node in (x[:lo+1],x[hi:]):
        np.testing.assert_array_equal(changed[np.searchsorted(changed,node)],node)
    old,new=volume(x,y),volume(changed,y)
    np.testing.assert_allclose(old,new,atol=2.e-11,rtol=0)
    return {"registered_x_interval_um":x[[lo,hi]].tolist(),"additional_x_cells":int(len(changed)-len(x)),
            "base_and_ridge_area_um2":old.tolist(),"fine_minus_original_area_um2":(new-old).tolist(),
            "exterior_x_nodes_bitwise_equal":True,"protocol_sha256":sha(PROTOCOL)}


def native(original):
    original_meta=json.loads(original.read_bytes())
    if (original_meta["raw_sha256"]!=sha(original.with_suffix(".npz")) or
        original_meta["requested_target"]!="gpu" or original_meta["local_tooth_nm"]!=20 or original_meta["geometry"]!="tidy3d"):
        raise ValueError("An original measured full 20 nm grating is required")
    measured={}
    for label,study in (("original",None),("refined",STUDY)):
        target,cfg,key,objects,arrays,m,coords=make("tidy3d",20,"device","cpu","plan",study=study)
        x=coords["edges_x_um"]
        # Unchanged physical cells whose full staggered material footprints are outside
        # the refined interval. One adjacent dual node on each shoulder is excluded.
        left=int(np.argmin(abs(x+49.6)));right=int(np.argmin(abs(x+9.5)))
        inv=np.asarray(arrays.inv_permittivities)
        scientific={k:m[k] for k in ("half_y_shape","dt_seconds","upper_z_colocated_um","output_x_lower_edge_um",
            "source_z_lower_edge_um","pml","source_eh_sha256","source_delay_sha256","epsilon_sha256")}
        scientific["apertures"]={k:array_sha(coords[k]) for k in ("upper_x_edges_um","upper_y_edges_um","port_y_edges_um","port_z_edges_um","edges_y_um","edges_z_um")}
        scientific["common_negative_x_inverse_epsilon_sha256"]=array_sha(inv[:,:left-1])
        scientific["common_positive_x_inverse_epsilon_sha256"]=array_sha(inv[:,right+1:])
        measured[label]=scientific
        del target,cfg,key,objects,arrays,m,coords,inv
        gc.collect()
    for k in measured["original"]:
        if k not in ("half_y_shape","epsilon_sha256") and measured["original"][k]!=measured["refined"][k]:
            raise ValueError("Unexpected perturbation of a verified native input: "+k)
    for k in ("half_y_shape","dt_seconds","upper_z_colocated_um","output_x_lower_edge_um","source_z_lower_edge_um","pml","source_eh_sha256","epsilon_sha256"):
        if original_meta[k]!=measured["original"][k]:raise ValueError("Nominal native GPU geometry mismatch: "+k)
    return measured


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);p.add_argument("--original-native",type=Path)
    a=p.parse_args();r=geometry()
    if a.original_native:r["native_host_constructions"]=native(a.original_native)
    a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
