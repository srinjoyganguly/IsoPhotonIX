"""Partition a measured 3D grating material change by silicon height and lateral boundaries."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts import calibrate_finite_grating as grating
from scripts.grating_residual_depth import apply as add_residual_correction
from scripts.qualify_fiber_apertures import ROOT, sha

PROTOCOL = ROOT / "docs/verification/finite-fiber-tidy-material-partition-protocol.json"


def fraction(x, width, lo, hi):
    return np.clip((np.minimum(x + width / 2, hi) - np.maximum(x - width / 2, lo)) / width, 0, 1)


def previous_average(values, axis):
    indices = np.maximum(0, np.arange(values.shape[axis]) - 1)
    return (values + np.take(values, indices, axis=axis)) / 2


def legacy_ridge(m, x, y, step):
    half = (m["guide_width"] + (m["width"] - m["guide_width"]) * np.clip(1 + x / m["taper"], 0, 1)) / 2
    taper = fraction(y[None, :], step, -half[:, None], half[:, None]) * fraction(x, step, -np.inf, 0)[:, None]
    teeth = np.zeros_like(x)
    for j in range(m["teeth"]):
        start = j * m["period"]
        teeth += fraction(x, step, start, start + m["fill"] * m["period"])
    return taper + teeth[:, None] * fraction(y, step, -m["width"] / 2, m["width"] / 2)


def vertical_shape(model, zs, component):
    step = 1 / model["resolution"]
    si, oxide = model["n_si"] ** 2, model["n_oxide"] ** 2
    old_cell = fraction(zs, step, 0, model["height"])
    if component == 2:
        new = 1 / (old_cell / si + (1 - old_cell) / oxide)
        old = oxide + (si - oxide) * old_cell
    else:
        new = oxide + (si - oxide) * fraction(zs - step / 2, step, 0, model["height"])
        old = oxide + (si - oxide) * previous_average(old_cell, 0)
    return new - old


def native_hashes(array, path, expected):
    report = json.loads(path.read_bytes())
    if (report["actual_device"] != "cuda:0" or not report["passed"]
            or report["settings"]["resolution"] != 12
            or report["settings"].get("grating_material_model", "volume-average") != expected):
        raise ValueError(f"Expected a completed r12 {expected} acquisition.")
    computed = [grating.digest(component) for component in array]
    if computed != list(report["stages"]["device"]["electric_component_permittivity_sha256"]):
        raise ValueError(f"Reconstructed {expected} permittivity differs from its native run.")
    return {"arrays_sha256": report["arrays_sha256"], "component_sha256": computed}


def audit(paths):
    m = grating.settings("tidy3d", 12, "direct-yee", grating_domain="mirror-y")
    shape, pml, axes = grating.grid(m)
    x, y, z = axes
    step = 1 / m["resolution"]
    scalar = grating.material(m, False)
    baseline = grating.aligned(scalar)
    del scalar
    film = add_residual_correction(m, axes, baseline.copy())
    direct = grating.ansys.silicon_on_yee_grid(m, axes, baseline.copy(), grating.straight_silicon_coverage)
    proof = {}
    for array, path, name in zip((baseline, film, direct), paths,
                                 ("volume-average", "residual-depth-only", "direct-yee"), strict=True):
        proof[name] = native_hashes(array, path, name)
    ridge = legacy_ridge(m, x, y, step)
    region_bounds = {"terminal": (-np.inf, -m["taper"]), "taper": (-m["taper"], 0),
                     "teeth": (0, m["period"] * m["teeth"]), "tail": (m["period"] * m["teeth"], np.inf)}
    mid = shape[1] // 2
    volume = np.s_[pml:-pml, mid:-pml, pml:-pml]
    terms = ("residual_vertical", "ridge_vertical", "lateral_remainder", "net")
    stats, controls = {}, {}
    for c, label in enumerate(("Ex", "Ey", "Ez")):
        lateral = ridge
        if c != 0:
            lateral = previous_average(lateral, 0)
        if c != 1:
            lateral = previous_average(lateral, 1)
        vertical = vertical_shape(m, z, c)
        baseline_c, film_c, direct_c = (a[c][volume].astype(float) for a in (baseline, film, direct))
        residual = film_c - baseline_c
        ridge_delta = lateral[pml:-pml, mid:-pml, None] * vertical[None, None, pml:-pml]
        net = direct_c - baseline_c
        remainder = direct_c - (film_c + ridge_delta)
        closure = np.max(np.abs(residual + ridge_delta + remainder - net))
        xc = (x if c == 0 else x - step / 2)[pml:-pml]
        regions = {name: (xc >= left) & (xc < right) for name, (left, right) in region_bounds.items()}
        if not np.all(np.sum(list(regions.values()), axis=0) == 1):
            raise ValueError("Material regions must exactly partition the domain.")
        controls[label] = dict(closure_epsilon=float(closure), uniform_column_peak=float(np.max(abs(vertical))),
                               uniform_column_signed_integral_um=float(np.sum(vertical) * step),
                               far_tail_peak=float(np.max(np.abs(ridge_delta[xc > m["period"] * m["teeth"] + 2 * step]))))
        stats[label] = {}
        for name, mask in regions.items():
            stats[label][name] = {}
            for term, values in zip(terms, (residual, ridge_delta, remainder, net), strict=True):
                region = values[mask]
                stats[label][name][term] = dict(signed_um3=float(region.sum() * step ** 3),
                                               absolute_um3=float(np.abs(region).sum() * step ** 3),
                                               max_absolute=float(np.max(np.abs(region))))
        if (closure > 2e-6 or controls[label]["far_tail_peak"] > 1e-12
                or controls[label]["uniform_column_peak"] < 0.01
                or (c < 2 and abs(controls[label]["uniform_column_signed_integral_um"]) > 1e-8)):
            raise ValueError(f"Failed analytical material control for {label}: {controls[label]}")
    return dict(protocol_sha256=sha(PROTOCOL), native=proof, resolution=m["resolution"],
                material="Dimensionless relative permittivity. Integrals span allocated positive-y non-PML cells.",
                regions_um={name: [None if not np.isfinite(v) else v for v in limits]
                            for name, limits in region_bounds.items()}, controls=controls, regions=stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path, nargs=3, metavar="RECEIPT")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.receipts)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
