"""Repeat both taper samplings after moving only the output termination."""
import gzip
import json

import numpy as np

from scripts import metric_collection as wide, metric_axial30 as fine
from scripts.metric_terminal_control import physical_grid
from scripts.metric_native_checkpoint import sha

GRID = {"lead-wide": ("collection", wide), "lead-fine": ("axial30", fine)}
PROTOCOL = wide.PROTOCOL.with_name("finite-fiber-lead-protocol.json")
CONFIG_FS, END_FS, DT = wide.CONFIG_FS, wide.END_FS, wide.DT
extend, courant, FixedHorizon = wide.extend, wide.courant, fine.FixedHorizon


def vertical(z, study):
    if study not in GRID:
        raise ValueError("Wrong lead control")
    return wide.vertical(z, wide.STUDY)


def grid(x, pml, study):
    return physical_grid(GRID[study][1].taper_grid(x), pml, "lead-6um")


def control(root, study, role):
    name, module = GRID[study]
    report = PROTOCOL.with_name(f"finite-fiber-{name}.json.gz")
    if sha(report) != json.loads(PROTOCOL.read_bytes())[name]:
        raise ValueError("Changed control review")
    prior = json.loads(gzip.decompress(report.read_bytes()))
    path = root/name/module.STUDY/"native"/f"tidy3d-mirror-y-20nm-{role}-run-gpu.json"
    preflight = root/name/"preflight.json"
    timing = "timings" if module is wide else "timing"
    binding = prior if module is wide else prior["prediction"]
    pins = prior[timing][role]
    if (sha(path) != pins["receipt_sha256"] or sha(path.with_suffix(".npz")) != pins["raw_sha256"]
            or sha(preflight) != binding["preflight_sha256"]):
        raise ValueError("Changed control fields or host plan")
    return path, json.loads(preflight.read_bytes())["stage" if module is wide else "stages"][role]["metadata"]


def check_extension(x, y, b):
    n = len(y)-len(x)
    if n <= 0 or b < 1 or b+1 >= len(x) or n != int(np.ceil(6/(x[b+1]-x[b]))):
        raise ValueError("Wrong extension length")
    np.testing.assert_array_equal(y[b+n:], x[b:])
    np.testing.assert_array_equal(y[:b], x[:b]-6.)
    np.testing.assert_allclose(np.diff(y[b:b+n+1]), 6./n, rtol=0, atol=2e-14)
    np.testing.assert_allclose(y[b], x[b]-6., rtol=0, atol=1e-14)
    return n


def check_native(root, meta, coords, host=False):
    from scripts.check_metric_etch import MATCH
    study = meta["physical_study"]
    path, plan = control(root, study, meta["role"])
    old = json.loads(path.read_bytes())
    if host:
        old["source_delay_sha256"] = plan["source_delay_sha256"]
    if meta["protocol_sha256"] != sha(PROTOCOL) or meta["dt_seconds"] != DT:
        raise ValueError("Wrong protocol or clock")
    old["physical_domain_um"][0][0] -= 6.
    for k in (*MATCH, "courant_factor", "grid_implementation_sha256", "observation_implementation_sha256"):
        if old[k] != meta[k]:
            raise ValueError("Changed " + k)
    with np.load(path.with_suffix(".npz")) as data:
        n = check_extension(data["edges_x_um"], coords["edges_x_um"], old["pml"]["thickness_grid_minx"])
        for k in ("edges_y_um", "edges_z_um", "upper_x_edges_um", "upper_y_edges_um",
                  "port_y_edges_um", "port_z_edges_um", "wavelength_um"):
            np.testing.assert_array_equal(data[k], coords[k])
    for k in ("half_y_shape", "represented_shape"):
        old[k][0] += n
        if old[k] != meta[k]:
            raise ValueError("Wrong grid shape")
    bounds = old["verified_native_slices"]
    for region in bounds.values():
        region[0] = [i+n for i in region[0]]
    if json.loads(json.dumps(meta["verified_native_slices"])) != bounds:
        raise ValueError("Moved source or monitor")
    return path
