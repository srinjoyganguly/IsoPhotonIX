"""Matched longitudinal refinement within the taper, upstream of the detector."""
import gzip
import json

import numpy as np

from scripts import metric_collection as parent
from scripts.metric_native_checkpoint import sha
from scripts.metric_etch_refinement import FixedHorizon

STUDY = "taper-inner-30nm"
PROTOCOL = parent.PROTOCOL.with_name("finite-fiber-axial30-protocol.json")
CONFIG_FS, END_FS, DT = parent.CONFIG_FS, parent.END_FS, parent.DT
extend, courant = parent.extend, parent.courant


def vertical(z, study):
    if study != STUDY:
        raise ValueError("Unknown longitudinal study")
    return parent.vertical(z, parent.STUDY)


def refine(x):
    """Keep every node beyond the two joins. Integrate inverse local pitch."""
    a,b = (int(np.argmin(abs(x-v))) for v in (-49.,-13.))
    if b-a!=900 or not np.allclose(np.diff(x[a-1:b+2]),.04,rtol=.001,atol=0):
        raise ValueError("Expected the earlier 40 nm interior")
    s = np.linspace(x[a],x[b],16385)
    pitch = np.maximum(.030,np.diff(x)[a]-.12*np.minimum(s-s[0],s[-1]-s))
    u = np.r_[0.,np.cumsum(np.diff(s)*.5*(1/pitch[1:]+1/pitch[:-1]))]
    new = np.interp(np.linspace(0,u[-1],int(np.ceil(u[-1]))+1),u,s)
    updated = np.r_[x[:a],new,x[b+1:]]
    h = np.diff(np.r_[x[a-1],new,x[b+1]])
    if min(h)<=0 or max(np.max(h[1:]/h[:-1]),np.max(h[:-1]/h[1:]))>1.15:
        raise ValueError("Unregistered mesh transition")
    np.testing.assert_array_equal(updated[:a+1],x[:a+1])
    np.testing.assert_array_equal(updated[-(len(x)-b):],x[b:])
    return updated


def taper_grid(x):
    return refine(parent.taper_grid(x))


def control(root,role):
    path = parent.PROTOCOL.with_name("finite-fiber-collection.json.gz")
    if sha(path)!=json.loads(PROTOCOL.read_bytes())["control"]:
        raise ValueError("Changed original comparison")
    stored = json.loads(gzip.decompress(path.read_bytes()))
    old = root/"collection"/parent.STUDY/"native"/f"tidy3d-mirror-y-20nm-{role}-run-gpu.json"
    pin = stored["timings"][role]
    if (sha(old)!=pin["receipt_sha256"] or sha(old.with_suffix(".npz"))!=pin["raw_sha256"]
            or sha(root/"collection/preflight.json")!=stored["preflight_sha256"]):
        raise ValueError("Changed previous observation or host receipt")
    return old


def check_native(root,meta,coords,host=False):
    from scripts.check_metric_etch import MATCH
    role = meta["role"]
    old = control(root,role)
    prior = json.loads(old.read_bytes())
    if host:
        prior["source_delay_sha256"] = json.loads((root/"collection/preflight.json").read_bytes())[
            "stage"][role]["metadata"]["source_delay_sha256"]
    if meta["physical_study"]!=STUDY or meta["protocol_sha256"]!=sha(PROTOCOL) or meta["dt_seconds"]!=DT:
        raise ValueError("Wrong study or time step")
    for key in (*MATCH,"courant_factor","grid_implementation_sha256","observation_implementation_sha256"):
        if meta[key]!=prior[key]:
            raise ValueError("Different "+key)
    with np.load(old.with_suffix(".npz")) as prev:
        np.testing.assert_array_equal(coords["edges_x_um"],refine(prev["edges_x_um"]))
        for k in ("edges_y_um","edges_z_um","upper_x_edges_um","upper_y_edges_um",
                  "port_y_edges_um","port_z_edges_um","wavelength_um"):
            np.testing.assert_array_equal(coords[k],prev[k])
    n = meta["half_y_shape"][0]-prior["half_y_shape"][0]
    slices = prior["verified_native_slices"]
    for k in ("upper","beam"):
        slices[k][0]=[i+n for i in slices[k][0]]
    if n<=0 or json.loads(json.dumps(meta["verified_native_slices"]))!=slices:
        raise ValueError("Unexpected receiver, beam or mesh")
    return old
