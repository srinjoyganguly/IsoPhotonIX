"""Test the native readout first, then compare independent FEM face traces."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from backend.mode_area import electric_mode_area
from scripts.check_strip_observation_grid import PRINTED, area, electric_at, measured
from scripts.measure_strip_sampling_window import OFFSETS, POL, PROOF, digest, points
from scripts.measure_strip_yee import PROTOCOL, RESOLUTIONS, identity


def faces(grid):
    y, z = np.meshgrid(abs(grid["y"]), abs(grid["z"]-.11), indexing="ij")
    a, b = abs(y-.25) <= 1e-12, abs(z-.11) <= 1e-12
    masks = dict(vertical=a & (z < .11-1e-12), horizontal=b & (y < .25-1e-12), corners=a & b)
    if any(not m.any() for m in masks.values()) or masks["corners"].sum() != 4:
        raise ValueError("Exact strip faces required.")
    return masks


def residual(pred, truth):
    norm = np.linalg.norm(truth)
    if not np.isfinite(norm) or not norm or not np.isfinite(pred).all():
        raise ValueError("Invalid reference or prediction.")
    return float(np.linalg.norm(pred-truth) / norm)


def reconstruct(raw, grid):
    """Compose signed and intensity interpolation from the same native Yee stencil."""
    field, moments = [], []
    for name in ("Ex", "Ey", "Ez"):
        src = dict(y=raw[name+"_y"], z=raw[name+"_z"])
        v = raw[name]
        if (v.shape != (2, len(src["y"]), len(src["z"])) or not np.isfinite(v).all()
                or any(not np.all(np.diff(axis) > 0) for axis in src.values())):
            raise ValueError("Malformed staggered field grid.")
        field.append(electric_at(dict(src, field=v[:, None]), grid)[:, 0])
        moments.append(electric_at(dict(src, field=abs(v[:, None])**2), grid)[:, 0])
    return np.stack(field, axis=1), np.stack(moments, axis=1)


def score_mode(E, I, reference, weights, masks, native_area, printed):
    free = ~np.logical_or.reduce(list(masks.values()))
    # Fit one complex scalar on the complement of all four faces and corners.
    x = E[:, free]
    gain = np.vdot(x, reference[:, free]) / np.vdot(x, x)
    v, component_i = E * gain, I * abs(gain)**2
    reference_i = np.sum(abs(reference)**2, axis=0)
    interp = np.sum(abs(v)**2, axis=0)
    side = np.where(masks["vertical"], component_i[1] - abs(v[1])**2, 0)
    intensities = np.array([interp, component_i.sum(axis=0), interp+side])
    areas = area(intensities, intensities**2, weights)
    np.testing.assert_allclose(areas[0], electric_mode_area(v, weights), rtol=1e-12)
    details = {}
    for name, m in dict(full=np.ones_like(free), **masks).items():
        details[name] = dict(nodes=int(m.sum()), E=residual(v[:, m], reference[:, m]),
                             I=[residual(row[m], reference_i[m]) for row in intensities])
    error = abs(areas[0]/native_area - 1)
    a, b, c = details["vertical"]["I"]
    return dict(scale=[gain.real, gain.imag], residual=details, areas_um2=areas.tolist(),
                area_error=error, within_printed=(abs(areas/printed-1) <= .01).tolist(),
                passes=bool(error <= 3e-6 and all(
                    row["E"] <= 1e-5 and row["I"][0] <= 2e-5 for row in details.values())),
                sidewall_discriminated=a < min(b, c))


def local(folder, yee, count):
    meta = json.loads((yee / f"r{count}.json").read_bytes())
    path = yee / f"r{count}.npz"
    if any(meta[k] != v for k, v in identity(folder, count).items()) or digest(path) != meta["sha256"]:
        raise ValueError("Wrong staggered acquisition.")
    grid = measured(folder, count)
    with np.load(path, allow_pickle=False) as raw:
        with np.load(folder / f"tidy-r{count}-native.npz", allow_pickle=False) as parent:
            np.testing.assert_allclose(raw["neff"], parent["neff"], atol=1e-9, rtol=0)
        E, I = reconstruct(raw, grid)
        shapes = {key: raw[key].shape for key in ("Ex", "Ey", "Ez")}
    mask = faces(grid)
    scores = {p: score_mode(E[j], I[j], grid["field"][j], grid["w"], mask, grid["area"][j], PRINTED[j])
              for j, p in enumerate(POL)}
    return dict(meta=meta, shapes=shapes, scores=scores)


def trace_errors(quadrants, target, masks):
    """Compare normal-component intensities (FEM order Ey,Ez,Ex vs Yee Ex,Ey,Ez)."""
    field_i = abs(quadrants.mean(axis=0))**2
    mean_i = (abs(quadrants)**2).mean(axis=0)
    free = ~np.logical_or.reduce(list(masks.values()))
    x = field_i[:, free].sum(axis=0)
    y = target[:, free].sum(axis=0)
    scale = np.dot(x, y) / np.dot(x, x)
    rows = {}
    for j, name in enumerate(("vertical", "horizontal")):
        mask = masks[name]
        reference = target[j+1, mask]
        rows[name] = [[residual(s[j, mask]*scale, reference),
                       float(np.sum(s[j, mask]*scale-reference) / reference.sum())]
                      for s in (field_i, mean_i)]
    return rows


def transfer(folder, fem):
    grid = measured(folder, 15)
    masks = {k: v.ravel() for k, v in faces(grid).items()}
    if [m.sum() for m in masks.values()] != [22, 42, 4]:
        raise ValueError("Wrong registered face lattice.")
    replay = json.loads(gzip.decompress((PROOF / "strip-sampling-window.json.gz").read_bytes()))
    pinned = json.loads((PROOF / "strip-observation-grid.json").read_bytes())["source_sha256"]
    targets = {}
    for n in (120, 150):
        src = measured(folder, n)
        if src["sha256"] != pinned[str(n)]:
            raise ValueError("Changed fine reference.")
        targets[n] = abs(electric_at(src, grid).reshape(2, 3, -1))**2
    rows = []
    for rec in replay["rows"]:
        name = rec["stage"]
        path = fem / (name+".npz")
        if digest(path) != rec["arrays_sha256"]:
            raise ValueError("Changed FEM quadrants.")
        with np.load(path, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["coordinates_um"], points(grid))
            electric = f["electric"]
        for delta, q in zip(OFFSETS, electric, strict=True):
            for n, target in targets.items():
                for j, pol in enumerate(POL):
                    rows.append(dict(stage=name, offset_um=delta, grid=n, polarization=pol,
                                     **trace_errors(q[:, j], target[j], masks)))
    if len(rows) != 32:
        raise ValueError("Incomplete comparison matrix.")
    summary = {}
    for pol in POL:
        summary[pol] = {}
        for name in ("vertical", "horizontal"):
            r = np.array([row[name] for row in rows if row["polarization"] == pol])
            wins = [int(np.sum(r[:, i, 0] < r[:, 1-i, 0])) for i in (0, 1)]
            summary[pol][name] = dict(wins=wins, all_prefer=[n == 16 for n in wins])
    return dict(metrics=["relative_L2", "signed_sum_over_reference_sum"], rows=rows, summary=summary)


def assess(folder, yee, fem):
    files = json.loads(PROTOCOL.read_bytes())["pins"]
    return dict(schema="isophotonix-strip-yee-readout-result-v1", protocol=digest(PROTOCOL),
                inputs={f: digest(PROOF / f) for f in files}, reduction=digest(Path(__file__)),
                order=["E_then_square", "square_then_average", "sidewall_Ey_square_first_local_only"],
                local=[local(folder, yee, n) for n in RESOLUTIONS], transfer=transfer(folder, fem))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "yee", "fem", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = assess(args.folder, args.yee, args.fem)
    with args.output.open("xb") as stream:
        stream.write(gzip.compress(json.dumps(result, allow_nan=False, separators=(",", ":")).encode(), mtime=0))
    print(result["transfer"]["summary"])
    for row in result["local"]:
        for pol, value in row["scores"].items():
            print(row["meta"]["grid"], pol, value)
