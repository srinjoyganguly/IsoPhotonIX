"""Translate the lateral PML while keeping the original finite source sheet."""
import json
from pathlib import Path

import numpy as np

from scripts import metric_collection as parent
from scripts.metric_native_checkpoint import sha
from scripts.metric_etch_refinement import FixedHorizon

STUDY = "upper-transverse"
PROTOCOL = parent.PROTOCOL.with_name("finite-fiber-transverse-protocol.json")
CONFIG_FS, END_FS, DT = parent.CONFIG_FS, parent.END_FS, parent.DT
extend, courant, taper_grid = parent.extend, parent.courant, parent.taper_grid
PAD, WIDE = 12, 11


def vertical(z, study):
    if study != STUDY:
        raise ValueError("Unknown transverse registration")
    return parent.vertical(z, parent.STUDY)


def lateral(y):
    """Preserve the original grid in full, including the previous absorbing cells."""
    if (len(y)%2 != 1 or not np.array_equal(y,-y[::-1]) or
            np.any(np.diff(y)<=0) or not np.isclose(y[-8],6.33) or
            not np.allclose(np.diff(y[-8:]),y[-1]-y[-2],atol=1e-13,rtol=0)):
        raise ValueError("Unexpected transverse grid")
    edge = y[-1]+np.arange(1,PAD+1)*(y[-1]-y[-2])
    return np.r_[-edge[::-1], y, edge]


def control(root, role):
    pins = json.loads(PROTOCOL.read_bytes())["control"]
    path = root/"collection"/parent.STUDY/"native"/f"tidy3d-mirror-y-20nm-{role}-run-gpu.json"
    if (sha(parent.PROTOCOL.with_name("finite-fiber-collection.json.gz"))!=pins["report"] or
            sha(root/"collection/preflight.json")!=pins["plan"] or sha(path)!=pins[role] or
            sha(path.with_suffix(".npz"))!=json.loads(path.read_bytes())["raw_sha256"]):
        raise ValueError("Different collection archive")
    return path


def check_native(root, meta, coords, host=False):
    role = meta["role"]
    path = control(root,role)
    old = json.loads(path.read_bytes())
    if host:
        plan = json.loads((root/"collection/preflight.json").read_bytes())
        old["source_delay_sha256"] = plan["stage"][role]["metadata"]["source_delay_sha256"]
    keys = ("dt_seconds","pml","source_z_lower_edge_um","upper_z_colocated_um","output_x_lower_edge_um",
            "source_eh_sha256","source_delay_sha256","courant_factor","source_ends_fs",
            "grid_implementation_sha256","observation_implementation_sha256","fdtdx_version","jax_version")
    shape = old["half_y_shape"]
    shape[1] += PAD
    slices = old["verified_native_slices"]
    slices["upper"][1][1] += WIDE
    if (meta["physical_study"]!=STUDY or meta["protocol_sha256"]!=sha(PROTOCOL) or
            meta["common_epsilon_sha256"]!=old["epsilon_sha256"] or
            json.loads(json.dumps(meta["verified_native_slices"]))!=slices or
            meta["half_y_shape"]!=shape or meta["dt_seconds"]!=DT):
        raise ValueError("Different source, material or domain registration")
    for key in keys:
        if meta[key]!=old[key]:
            raise ValueError("Changed "+key)
    with np.load(path.with_suffix(".npz")) as previous:
        np.testing.assert_array_equal(lateral(previous["edges_y_um"]),coords["edges_y_um"])
        np.testing.assert_array_equal(previous["upper_y_edges_um"],coords["upper_y_edges_um"][WIDE:-WIDE])
        for key in ("edges_x_um","edges_z_um","upper_x_edges_um","port_y_edges_um",
                    "port_z_edges_um","wavelength_um"):
            np.testing.assert_array_equal(previous[key],coords[key])
    return path
