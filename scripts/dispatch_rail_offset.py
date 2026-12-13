"""Bound the existing rail worker to a disjoint partition of the same matrix."""
import argparse
import json
import os
from pathlib import Path

from scripts import measure_rail_offset as worker

RESOURCES = Path("docs/verification/circuit-rail-offset-resources.json")


def partition(cases, lane):
    change = json.loads(RESOURCES.read_bytes())
    if (worker.digest(worker.PROTOCOL) != change["protocol_sha256"]
            or worker.digest(Path(worker.__file__)) != change["worker_sha256"]):
        raise ValueError("The resource extension requires the original worker and protocol")
    return [c for c in cases[lane % 2::2] if (not c.uniform and c.mesh == 40) == (lane >= 2)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--lane", type=int, choices=range(4), required=True)
    p.add_argument("--cpu", type=int, required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    import meep as mp
    if mp.__version__ != "1.35.0" or mp.count_processors() != 1:
        raise RuntimeError("Expected serial Meep 1.35.0")
    mp.verbosity(0)
    spec, _, cases = worker.registered()
    args.root.mkdir(exist_ok=True, parents=True)
    print("Resources", worker.digest(RESOURCES), "lane", args.lane, flush=True)
    for case in partition(cases, args.lane):
        folder = args.root/case.name
        if args.resume and folder.exists():
            worker.checked(folder, case, spec)
            continue
        folder.mkdir()
        print("Starting", case.name, flush=True)
        worker.acquire(mp, case, spec, folder)
        worker.checked(folder, case, spec)


if __name__ == "__main__":
    main()
