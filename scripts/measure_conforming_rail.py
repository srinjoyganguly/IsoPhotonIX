"""One CPU process per checkpoint, avoiding accumulated sparse factorisations."""
import argparse
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
import os
from pathlib import Path
import resource
from time import perf_counter

PLAN = Path("docs/verification/circuit-rail-conforming-protocol.json")
OP = Path("scripts/propagate_rail.py")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def cases():
    spec = json.loads(PLAN.read_bytes())
    for file, expected in spec["sha256"].items():
        if digest(Path(file)) != expected:
            raise ValueError("Changed input "+file)
    w, m, k = (spec[key] for key in ("width_um", "layers", "k_cycles_per_um"))
    return spec, {"f": list(product(w, spec["wavelength_um"], spec["fem"])),
                  "b": [(h, None, [.6, 1.2], 0, k[1]) for h in m]
                  + list(product(m, w, spec["box_um"], spec["q"], k))}


def measure(root, key, args, acquire=False):
    fem = key[0] == "f"
    path = root/(key+".json")
    raw = path.with_suffix(".npz")
    check = path.with_suffix(".sha256")
    packages = {"numpy": "2.4.6", "scipy": "1.17.1"}
    if fem:
        packages.update({"scikit-fem": "12.0.2", "femwell": "0.1.12"})
    cfg = dict(args=list(args), target="CPU", versions=packages, protocol=digest(PLAN),
               worker=digest(Path(__file__)), operator=None if fem else digest(OP))
    if acquire and not path.exists():
        affinity = sorted(os.sched_getaffinity(0))
        env = dict(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        if (len(affinity) != 1 or any(os.getenv(k) != v for k, v in env.items())
                or any(version(k) != v for k, v in packages.items())):
            raise RuntimeError("Expected the pinned single-thread CPU worker")
        start = perf_counter()
        if fem:
            from scripts.check_measured_corners_fem import solve
            w, wave, (n, span, flip) = args
            data = solve(w, .25, n, span, flip, 2, top=w, wavelength=wave,
                         core=3.48, cladding=1.45, guess=3.475)
        else:
            from scripts.propagate_rail import solve
            data = solve(raw, *args)
            data["raw"] = digest(raw)
        data.update(cfg, affinity=affinity, seconds=perf_counter()-start,
                    peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        with path.open("x") as f:
            json.dump(data, f, allow_nan=False, sort_keys=True)
        with check.open("x") as f:
            f.write(digest(path))
    row = json.loads(path.read_bytes())
    if (any(row[k] != v for k, v in cfg.items()) or digest(path) != check.read_text()
            or len(row["affinity"]) != 1 or not fem and digest(raw) != row["raw"]):
        raise ValueError("Checkpoint identity mismatch "+key)
    return dict(row, sha256=digest(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("key", help="f0..23 for FEM, b0..146 for Bloch")
    a = parser.parse_args()
    args = cases()[1][a.key[0]][int(a.key[1:])]
    print("Start", a.key, args, flush=True)
    row = measure(a.root, a.key, args, True)
    print(a.key, row.get("neff", row.get("frequency")), row["seconds"], row["peak_KiB"], flush=True)
