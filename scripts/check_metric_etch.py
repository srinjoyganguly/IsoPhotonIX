"""CPU input audit for the fixed-step, vertical-etch grating experiment."""
import argparse
import gc
import json
from pathlib import Path

import numpy as np

from scripts.measure_finite_metric import array_sha, make, sha
from scripts.metric_etch_refinement import CONTROL, DT, PROTOCOL, REFINED, STUDIES, vertical
from scripts.metric_taper_refinement import STUDY as AXIAL

AXIAL_RECEIPT = PROTOCOL.with_name("finite-fiber-taper-axial.json")
FIXED = ("geometry", "domain", "local_tooth_nm", "physical_domain_um", "source_z_lower_edge_um",
         "source_eh_sha256", "source_ends_fs", "upper_z_lower_edge_um", "upper_z_colocated_um",
         "output_x_lower_edge_um", "pml", "fdtdx_version", "jax_version")
MATCH = FIXED + ("source_delay_sha256", "dt_seconds")
SAME_AXES = ("edges_x_um", "edges_y_um", "upper_x_edges_um", "upper_y_edges_um", "port_y_edges_um", "wavelength_um")


def read(path):
    return json.loads(path.read_bytes())


def axial_inputs(root):
    protocol = read(PROTOCOL)
    if (sha(AXIAL_RECEIPT) != protocol["axial_receipt_sha256"]
            or sha(Path(__file__).with_name("metric_taper_refinement.py")) != protocol["taper_source_sha256"]):
        raise ValueError("The registered axial receipt or taper implementation changed")
    case = root / AXIAL
    old = read(AXIAL_RECEIPT)
    if sha(case / "spectrum.json") != old["wall_timing"]["spectrum_sha256"]:
        raise ValueError("Unregistered taper spectrum")
    for role, row in old["stages"].items():
        meta = case / "native" / f"tidy3d-mirror-y-20nm-{role}-run-gpu.json"
        if sha(meta) != row["receipt_sha256"] or sha(meta.with_suffix(".npz")) != row["raw_sha256"]:
            raise ValueError("Changed taper archive or native metadata")
    return read(case / "spectrum.json")


def validate_axes(original, actual, study):
    for key in SAME_AXES:
        np.testing.assert_array_equal(actual[key], original[key], err_msg=key)
    for key in ("edges_z_um", "port_z_edges_um"):
        np.testing.assert_array_equal(actual[key], vertical(original[key], study), err_msg=key)


def preflight(root):
    original = axial_inputs(root)
    previous = original["native"]["device"]
    plan = read(PROTOCOL)
    audit = {"protocol_sha256": sha(PROTOCOL), "study": {}}
    field = root / AXIAL / "native/tidy3d-mirror-y-20nm-device-run-gpu.npz"
    for study, label in zip(STUDIES, ("control", "refined"), strict=True):
        target, cfg, key, objs, arrays, meta, coords = make("tidy3d", 20, "device", "cpu", "plan", study=study)
        if (target.platform != "cpu" or meta["dt_seconds"] != DT or meta["half_y_shape"] != plan[label+"_half_y_shape"]
                or any(meta[k] != previous[k] for k in FIXED)):
            raise ValueError("Unexpected native host construction or changed physical inputs")
        if study == CONTROL and meta["epsilon_sha256"] != previous["epsilon_sha256"]:
            raise ValueError("Time-only arm modifies the axial device")
        with np.load(field) as old:
            validate_axes(old, coords, study)
        inv = np.asarray(arrays.inv_permittivities)
        z = coords["edges_z_um"]
        low, high = (int(np.argmin(abs(z-t))) for t in (.1, .26))
        # Remove the changed material band and its two interface stencils from this comparison.
        exterior = [array_sha(inv[..., :low-1]), array_sha(inv[..., high+1:])]
        anchor = {k:meta[k] for k in MATCH}
        if study == CONTROL:
            fixed = (anchor, exterior)
        elif (anchor, exterior) != fixed:
            raise ValueError("A registered anchor or exterior inverse permittivity changed")
        audit["study"][study] = dict(half_y_shape=meta["half_y_shape"], cells=int(np.prod(meta["half_y_shape"])),
            courant_factor=cfg.courant_factor, dt_seconds=cfg.time_step_duration, z_um=z[low:high+1].tolist(),
            epsilon_sha256=meta["epsilon_sha256"], exterior_sha256=exterior, source_eh_sha256=meta["source_eh_sha256"],
            upper_um=meta["upper_z_colocated_um"], output_x_um=meta["output_x_lower_edge_um"],
            source_delay_host_sha256=meta["source_delay_sha256"], worker_sha256=meta["worker_sha256"])
        del arrays, inv, cfg, key, objs, coords, meta, target
        gc.collect()
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = preflight(args.root)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
