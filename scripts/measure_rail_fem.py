"""Measure the independent 1550 nm conforming Maxwell controls, one solve at a time."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource

from scripts.measure_rail_refinement import PLAN, digest, experiment

CASES = ((4., True), (4., False), (5., False))


def identity(span, flip):
    return dict(protocol_sha256=digest(PLAN), driver_sha256=digest(Path(__file__)),
                geometry_um=[.5, .25], span_um=span, flipped_diagonal=flip,
                target="CPU", core=3.48, cladding=1.45, wavelength_um=1.55,
                cells_over_height=22, element_order=2, guess=3.475)


def stage(root, span, flip):
    return root/f"span-{span:g}-flip-{int(flip)}.json"


def load(root, span, flip):
    path = stage(root, span, flip)
    row = json.loads(path.read_bytes())
    if (any(row[k] != v for k, v in identity(span, flip).items())
            or row["femwell"] != "0.1.12" or row["skfem"] != "12.0.2"
            or len(row["affinity"]) != 1
            or path.with_suffix(".sha256").read_text().strip() != digest(path)):
        raise ValueError("Changed FEM mesh, environment or data")
    return dict(**row, stage_sha256=digest(path))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--cpu", type=int, required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    experiment()
    from scripts.check_measured_corners_fem import solve
    args.root.mkdir(parents=True, exist_ok=True)
    for span, flip in CASES:
        path = stage(args.root, span, flip)
        if not (args.resume and path.exists()):
            cfg = identity(span, flip)
            print("Starting", path.name, flush=True)
            solution = solve(*cfg["geometry_um"], cfg["cells_over_height"], span, flip,
                             cfg["element_order"], top=cfg["geometry_um"][0],
                             wavelength=cfg["wavelength_um"], core=cfg["core"],
                             cladding=cfg["cladding"], guess=cfg["guess"])
            record = {**cfg, **solution, "affinity": sorted(os.sched_getaffinity(0)),
                      "worker_peak_KiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      "femwell": version("femwell"), "skfem": version("scikit-fem"),
                      "numpy": version("numpy"), "scipy": version("scipy")}
            with path.open("x") as handle:
                json.dump(record, handle, allow_nan=False, indent=2)
            with path.with_suffix(".sha256").open("x") as handle:
                handle.write(digest(path)+"\n")
        row = load(args.root, span, flip)
        print(path.name, row["neff"], row["elapsed_s"], row["worker_peak_KiB"], flush=True)


if __name__ == "__main__":
    main()
