"""Verify a boundary-aware Yee reconstruction with the separate r90 solve."""
import argparse
import gzip
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

from scripts.review_strip_yee import (POL, PRINTED, PROOF, RESOLUTIONS, digest, faces, identity,
                                       measured, reconstruct, residual, score_mode)

PLAN = PROOF / "strip-yee-boundary-protocol.json"
PARENT = PROOF / "strip-yee-readout.json.gz"


def acquire(folder, yee):
    import tidy3d as td
    from tidy3d.plugins import waveguide

    if os.environ.get("JAX_PLATFORMS") != "cpu" or os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        raise ValueError("Use the registered single-thread CPU environment.")
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    meta = identity(folder, 90)
    source = Path(td.__file__).parent / "components/mode/mode_solver.py"
    if td.__version__ != meta["package"] or digest(source) != meta["solver"]:
        raise ValueError("Wrong installed solver.")
    path, raw = yee / "r90.json", yee / "r90.npz"
    if path.exists() or raw.exists():
        raise FileExistsError("Use replay for an existing acquisition.")
    start = time.monotonic()
    core = td.material_library["cSi"]["Li1993_293K"]
    clad = td.material_library["SiO2"]["Horiba"]
    eps = [complex(m.eps_model(td.C_0/1.55)) for m in (core, clad)]
    np.testing.assert_array_equal(eps, [complex(*p) for p in meta["geometry"]["native_epsilon"]])
    guide = waveguide.RectangularDielectric(
        wavelength=1.55, core_width=.5, core_thickness=.22, core_medium=core, clad_medium=clad,
        mode_spec=td.ModeSpec(num_modes=2), grid_resolution=90)
    data = guide.mode_solver.updated_copy(colocate=False).solve()
    if data.monitor.colocate:
        raise ValueError("Staggered fields required.")
    arrays = dict(neff=np.asarray(data.n_complex).ravel())
    for name in ("Ex", "Ey", "Ez"):
        f = data.field_components[name].squeeze(dim=("x", "f"), drop=True)
        arrays[name] = np.asarray(f.transpose("mode_index", "y", "z"))
        arrays[name+"_y"], arrays[name+"_z"] = np.asarray(f.y), np.asarray(f.z)
    with raw.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    meta.update(acquisition=digest(Path(__file__)), protocol=digest(PLAN), sha256=digest(raw),
                seconds=time.monotonic()-start, peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with path.open("x") as stream:
        json.dump(meta, stream, allow_nan=False, indent=2)
    print(meta, flush=True)


def bounded(raw, grid):
    """Complete the native stencil on the physical boundary only. No extrapolation."""
    # A staggered normal component has one exterior point at each end. Assign
    # its nearest interior value so the boundary interpolation uses that value.
    data = dict(raw)
    for name, axis in (("Ey", "y"), ("Ez", "z")):
        nodes = data[name+"_"+axis]
        targets = grid[axis]
        if (len(nodes) != len(targets)+1 or not np.all(nodes[:-1] < targets)
                or not np.all(targets < nodes[1:])):
            raise ValueError("Wrong staggered edge positions.")
        data[name] = data[name].copy()
        component = np.moveaxis(data[name], 1 if axis == "y" else 2, -1)
        if np.any(component[..., [0, -1]] != 0):
            raise ValueError("Exterior samples are not padding.")
        component[..., [0, -1]] = component[..., [1, -2]]
    return reconstruct(data, grid)


def review(folder, yee):
    if digest(PARENT) != json.loads(PLAN.read_bytes())["parent"]:
        raise ValueError("Parent result has changed.")
    stages = []
    for n in (*RESOLUTIONS, 90):
        path = yee / f"r{n}.npz"
        meta = json.loads(path.with_suffix(".json").read_bytes())
        expected = identity(folder, n)
        if n == 90:
            expected.update(protocol=digest(PLAN), acquisition=digest(Path(__file__)))
        if digest(path) != meta["sha256"] or any(meta[k] != v for k, v in expected.items()):
            raise ValueError("Unmatched staggered record.")
        grid = measured(folder, n)
        with np.load(path, allow_pickle=False) as raw:
            with np.load(folder / f"tidy-r{n}-native.npz", allow_pickle=False) as ref:
                np.testing.assert_allclose(raw["neff"], ref["neff"], atol=1e-9, rtol=0)
            old = reconstruct(raw, grid)
            new = bounded(raw, grid)
        common = (slice(None), slice(None), slice(1, -1), slice(1, -1))
        interior = residual(new[0][common], old[0][common])
        def score(fields):
            E, I = fields
            return {p: score_mode(E[j], I[j], grid["field"][j], grid["w"], faces(grid),
                                  grid["area"][j], PRINTED[j]) for j, p in enumerate(POL)}
        stages.append(dict(meta=meta, interior_change=interior, corrected=score(new)))
        if n == 90:
            stages[-1]["original"] = score(old)
    last = stages[-1]
    validated = (last["original"]["quasi_TM"]["residual"]["full"]["E"] > 1e-5
                 and all(row["passes"] and row["sidewall_discriminated"]
                         for row in last["corrected"].values()) and last["interior_change"] < 1e-12)
    return dict(protocol=digest(PLAN), reducer=digest(Path(__file__)),
                predictor=digest(Path(__file__).with_name("review_strip_yee.py")),
                stages=stages, heldout_boundary_supported=validated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("yee", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--acquire", action="store_true")
    action.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.acquire:
        acquire(args.folder, args.yee)
    else:
        result = review(args.folder, args.yee)
        with args.out.open("xb") as stream:
            stream.write(gzip.compress(json.dumps(result, allow_nan=False, separators=(",", ":")).encode(), mtime=0))
        print(result["heldout_boundary_supported"], result["stages"][-1])
