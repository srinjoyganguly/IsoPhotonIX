"""Acquire native staggered strip fields. Use only the pinned local CPU solver."""
import argparse
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

from scripts.measure_strip_sampling_window import PROOF, digest

PROTOCOL = PROOF / "strip-yee-readout-protocol.json"
RESOLUTIONS = (15, 30, 60)


def identity(folder, count):
    source = json.loads((PROOF / "strip-observation-grid.json").read_bytes())
    parent = json.loads((folder / f"tidy-r{count}-native.json").read_bytes())
    expected = source["source_sha256"][str(count)]
    if (parent["array_sha256"] != expected or digest(folder / parent["array_file"]) != expected
            or parent["protocol_sha256"] != digest(PROOF / "strip-mode-area-protocol.json")):
        raise ValueError("Changed parent field or protocol.")
    return dict(source_sha256=expected, protocol=digest(PROTOCOL), acquisition=digest(Path(__file__)),
                geometry=parent["geometry"], grid=count, device="CPU", package=parent["solver_package"],
                solver=parent["installed_solver_source_sha256"])


def stage(folder, out, count):
    import tidy3d as td
    from tidy3d.plugins import waveguide

    if count not in RESOLUTIONS:
        raise ValueError("Unregistered grid.")
    record = identity(folder, count)
    solver = Path(td.__file__).parent / "components/mode/mode_solver.py"
    if td.__version__ != record["package"] or digest(solver) != record["solver"]:
        raise ValueError("Changed Tidy3D installation.")
    path, raw = out / f"r{count}.json", out / f"r{count}.npz"
    if path.exists():
        old = json.loads(path.read_bytes())
        if any(old[k] != v for k, v in record.items()) or digest(raw) != old["sha256"]:
            raise ValueError("Invalid completed checkpoint.")
        print("verified", path)
        return
    if raw.exists():
        raise FileExistsError(raw)
    start = time.monotonic()
    core = td.material_library["cSi"]["Li1993_293K"]
    clad = td.material_library["SiO2"]["Horiba"]
    eps = [complex(m.eps_model(td.C_0/1.55)) for m in (core, clad)]
    np.testing.assert_array_equal(eps, [complex(*p) for p in record["geometry"]["native_epsilon"]])
    guide = waveguide.RectangularDielectric(
        wavelength=1.55, core_width=.5, core_thickness=.22, core_medium=core, clad_medium=clad,
        mode_spec=td.ModeSpec(num_modes=2, group_index_step=count == 15),
        **({} if count == 15 else {"grid_resolution": count}))
    if guide.grid_resolution != count or not guide.mode_solver.colocate:
        raise ValueError("Unexpected solver defaults.")
    data = guide.mode_solver.updated_copy(colocate=False).solve()
    if data.monitor.colocate:
        raise ValueError("Staggered fields required.")
    arrays = dict(neff=np.asarray(data.n_complex).ravel())
    for key in ("Ex", "Ey", "Ez"):
        f = data.field_components[key].squeeze(dim=("x", "f"), drop=True)
        arrays[key] = np.asarray(f.transpose("mode_index", "y", "z"))
        arrays[key+"_y"], arrays[key+"_z"] = np.asarray(f.y), np.asarray(f.z)
    if any(not np.isfinite(a).all() or not a.size for a in arrays.values()):
        raise ValueError("Missing or non-finite fields.")
    with raw.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    record.update(sha256=digest(raw), seconds=time.monotonic()-start,
                  peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with path.open("x") as stream:
        json.dump(record, stream, allow_nan=False, indent=2)
    print(path, record["seconds"], record["peak_KiB"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if os.environ.get("JAX_PLATFORMS") != "cpu" or os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        raise ValueError("Use the registered single-thread CPU environment.")
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    args.out.mkdir(exist_ok=True, parents=True)
    for resolution in RESOLUTIONS:
        stage(args.folder, args.out, resolution)
