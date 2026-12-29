"""Extend only the Gaussian sheet to the previous upper-transverse detector edges."""
import gzip
import json

import numpy as np

from scripts import metric_transverse as old
from scripts.metric_native_checkpoint import sha

STUDY="sheet-wide"
PROTOCOL=old.PROTOCOL.with_name("finite-fiber-sheet-protocol.json")
PAD,WIDE,DT=old.PAD,old.WIDE,old.DT
CONFIG_FS,END_FS=old.CONFIG_FS,old.END_FS
lateral,extend,courant,taper_grid=old.lateral,old.extend,old.courant,old.taper_grid
FixedHorizon=old.FixedHorizon


def vertical(z,study):
    if study!=STUDY:
        raise ValueError("Wrong sheet")
    return old.vertical(z,old.STUDY)


def proof(x,y,e,h,delay):
    from scripts.calibrate_finite_grating import sampled_gaussian_fields,digest
    if len(y)!=192 or delay.shape!=(2,3,750,96,1) or not np.all(delay==delay[:,:,:,:1]):
        raise ValueError("Unexpected width or transverse delay")
    np.testing.assert_array_equal(y,-y[::-1])
    v=np.stack((e,h))
    np.testing.assert_array_equal(v,v[:,:,:,::-1])
    ref=np.stack(sampled_gaussian_fields(x,y[WIDE:-WIDE],3.6,5.4,14.5))
    a,b=v[:,:,:,WIDE:-WIDE].astype(float),ref.astype(float)
    g=np.vdot(a,b)/np.vdot(b,b)
    err=np.linalg.norm(a-g*b)/np.linalg.norm(a)
    if not (g>0 and err<=1e-6):
        raise ValueError("Source changed inside original aperture")
    return dict(sheet_gain=float(g),sheet_error=float(err),original_eh=digest(ref),
                original_delay=digest(delay[:,:,:,:85]))


def control(root,role):
    archive=PROTOCOL.with_name("finite-fiber-transverse.json.gz")
    if sha(archive)!=json.loads(PROTOCOL.read_bytes())["control"]:
        raise ValueError("Changed transverse study")
    report=json.loads(gzip.decompress(archive.read_bytes()))
    pin=report["timing"][role]
    p=root/"transverse"
    f=p/old.STUDY/"native"/f"tidy3d-mirror-y-20nm-{role}-run-gpu.json"
    if (sha(f)!=pin["receipt_sha256"] or sha(f.with_suffix(".npz"))!=pin["raw_sha256"]
            or sha(p/"preflight.json")!=report["preflight_sha256"]):
        raise ValueError("Changed transverse control")
    return f


def check_native(root,meta,coords,host=False):
    role=meta["role"]
    f=control(root,role)
    m=json.loads(f.read_bytes())
    prior=json.loads((root/"transverse/preflight.json").read_bytes())[role]["metadata"] if host else m
    expected=m["verified_native_slices"]
    expected["beam"][1][1]+=WIDE
    if (meta["physical_study"]!=STUDY or meta["protocol_sha256"]!=sha(PROTOCOL)
            or json.loads(json.dumps(meta["verified_native_slices"]))!=expected
            or meta["original_eh"]!=m["source_eh_sha256"] or meta["original_delay"]!=prior["source_delay_sha256"]
            or not (meta["sheet_gain"]>0 and meta["sheet_error"]<=1e-6)):
        raise ValueError("Changed illumination control")
    for k in ("dt_seconds","courant_factor","source_ends_fs","source_z_lower_edge_um","upper_z_colocated_um",
              "pml","epsilon_sha256","half_y_shape","output_x_lower_edge_um","fdtdx_version","jax_version"):
        if meta[k]!=m[k]:
            raise ValueError("Changed "+k)
    with np.load(f.with_suffix(".npz")) as z:
        for k in ("edges_x_um","edges_y_um","edges_z_um","upper_x_edges_um","upper_y_edges_um",
                  "port_y_edges_um","port_z_edges_um","wavelength_um"):
            np.testing.assert_array_equal(z[k],coords[k])
    return f
