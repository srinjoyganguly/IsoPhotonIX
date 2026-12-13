"""Evaluate discontinuous interface fields over fixed physical apertures."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from backend.mode_area import dual_widths, electric_mode_area
from scripts.measure_strip_sampling_window import (
    CASES, OFFSETS, POL, PROOF, PROTOCOL, digest, inputs, points,
)
from scripts.check_strip_observation_grid import PRINTED

RULES = ("equal_moments", "equal_field", "silicon_side", "cladding_side", "horizontal_field")
CROPS = (None, 3., 2.)


def aperture(grid, span):
    if span is None:
        return grid["w"]
    half = span / 2
    limits = [-half, half]
    edges = (grid["ye"], grid["ze"] - .11)
    if span <= 0 or any(a[0] > -half or a[-1] < half for a in edges):
        raise ValueError("Requested aperture outside measured support.")
    widths = [np.maximum(0., np.minimum(a[1:], half) - np.maximum(a[:-1], -half)) for a in edges]
    w = np.outer(*widths)
    other = np.outer(dual_widths(grid["y"], limits), dual_widths(grid["z"] - .11, limits))
    np.testing.assert_allclose(w, other, rtol=0, atol=1e-14)
    np.testing.assert_allclose(w.sum(), span**2, rtol=1e-13)
    return w


def observations(electric, coords, weights):
    """One offset. Quadrants ordered (--,-+,+-,++), then polarization, component, node."""
    core = (abs(coords[:, 0]) < .25) & (abs(coords[:, 1]) < .11)
    mixed = core.any(axis=0) & ~core.all(axis=0)
    horizontal = mixed & (core[0] == core[2]) & (core[1] == core[3])
    if (mixed.sum(), horizontal.sum()) != (68, 42):
        raise ValueError("The dielectric faces no longer match the original lattice.")
    if electric.shape != (4, 2, 3, weights.size) or not np.isfinite(electric).all():
        raise ValueError("Incomplete signed E.")
    w = weights.ravel()

    def integrate(i, fourth):
        return (i @ w)**2 / (fourth @ w)

    i = np.sum(abs(electric)**2, axis=2)
    first, second = i.mean(axis=0), (i**2).mean(axis=0)
    values = [integrate(first, second)]
    for mask in (np.ones_like(core), core, ~core):
        use = mask | ~mixed
        field = (electric * use[:, None, None, :]).sum(axis=0) / use.sum(axis=0)
        intensity = np.sum(abs(field)**2, axis=1)
        a = integrate(intensity, intensity**2)
        np.testing.assert_allclose(a, electric_mode_area(field.reshape(2, 3, *weights.shape), weights),
                                   rtol=1e-12, atol=0)
        values.append(a)
    face = np.sum(abs(electric.mean(axis=0))**2, axis=1)
    values.append(integrate(np.where(horizontal, face, first), np.where(horizontal, face**2, second)))
    return np.stack(values, axis=-1)


def check_stage(folder, count, span, grid):
    name = f"height{count}-span{span}"
    row = json.loads((folder / f"{name}.json").read_bytes())
    raw = folder / f"{name}.npz"
    expected = (name, digest(PROTOCOL), digest(Path(__file__).with_name("measure_strip_sampling_window.py")),
                "CPU", digest(raw))
    if tuple(row[k] for k in ("stage", "protocol", "acquisition", "device", "arrays_sha256")) != expected:
        raise ValueError(f"Different field identity for {name}.")
    with np.load(raw, allow_pickle=False) as data:
        coords = data["coordinates_um"]
        np.testing.assert_array_equal(coords, points(grid))
        electric = data["electric"]
    row["area_um2"] = [[observations(e, c, aperture(grid, s)).tolist() for s in CROPS]
                       for e, c in zip(electric, coords, strict=True)]
    return row


def gates(rows, reference):
    """Dimensions are domain, mesh, offset, crop, polarization and observation."""
    a = np.array([r["area_um2"] for r in rows]).reshape(2, 2, 2, 3, 2, 5)
    volume = np.array([[m["area_um2"] for m in r["volume"]] for r in rows]).reshape(2, 2, 2)
    original = reference["stages"][-1]["modes"]
    sample = np.array([[[original[p]["observations"][j]["area_um2"][rule] for rule in RULES[:4]]
                        for p in POL] for j in range(2)])
    physical = np.array([original[p]["physical"]["area_um2"] for p in POL])

    def grade(change, limit):
        return {"max_abs_fraction": change.tolist(), "pass": (change < limit).tolist()}

    return {
        "mesh": grade(abs(a[:, 1] / a[:, 0] - 1).max(axis=(0, 1, 2)), .01),
        "domain": grade(abs(a[1] / a[0] - 1).max(axis=(0, 1, 2)), .01),
        "offset": grade(abs(a[:, :, 1] / a[:, :, 0] - 1).max(axis=(0, 1, 2)), .001),
        "volume_mesh": grade(abs(volume[:, 1] / volume[:, 0] - 1).max(axis=0), .01),
        "volume_domain": grade(abs(volume[1] / volume[0] - 1).max(axis=0), .01),
        "reproduce": grade(abs(a[0, 1, :, 0, :, :4] / sample - 1).max(axis=0), .001),
        "volume_reproduce": grade(abs(volume[0, 1] / physical - 1), .001),
        "full_printed_pass": (abs(a[:, 1, :, 0] / PRINTED[:, None] - 1) <= .01).tolist(),
        "volume_printed_pass": (abs(volume[:, 1] / PRINTED - 1) <= .01).tolist(),
    }


def reduce(folder, out):
    grid, _ = inputs(folder)
    rows = [check_stage(out, count, span, grid) for count, span in CASES]
    control = json.loads((PROOF / "strip-interface-observation.json").read_bytes())
    return dict(protocol_sha256=digest(PROTOCOL), reduction_sha256=digest(Path(__file__)),
                area_axes=["offset_um", "crop_um", "polarization", "rule"],
                offset_um=OFFSETS.tolist(), crop_um=["full", 3, 2], polarization=POL, rule=RULES,
                printed_area_um2=PRINTED.tolist(), rows=rows, gates=gates(rows, control))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("stages", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report = reduce(args.folder, args.stages)
    blob = json.dumps(report, indent=2, allow_nan=False).encode() + b"\n"
    with args.output.open("xb") as stream:
        stream.write(gzip.compress(blob, mtime=0) if args.output.suffix == ".gz" else blob)
    print(json.dumps(report["gates"], indent=2))
