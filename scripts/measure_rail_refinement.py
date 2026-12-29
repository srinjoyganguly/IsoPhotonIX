"""Extend the unchanged rail worker to the two held-out meshes on CPU."""
import argparse
import json
import os
from pathlib import Path

from scripts import measure_rail_offset as rail
from scripts.measure_circuit_bloch import digest

PLAN = rail.PROTOCOL.with_name("circuit-rail-refinement-protocol.json")
ARCHIVE = PLAN.with_name("circuit-rail-offset.json.gz")


def experiment():
    spec = json.loads(PLAN.read_bytes())
    for name, expected in spec["inputs_sha256"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Changed prior input {name}")
    old, parent, _ = rail.registered()
    if (spec["offsets_cells"] != old["offsets_cells"] or spec["length_um"] != old["length_um"]
            or spec["transverse_um"] != {"original": old["transverse_um"]["original"]}):
        raise ValueError("Registration or geometry changed")
    ks = parent["fixed"]["k_cycles_per_um"]
    meshes = spec["meshes_per_um"]
    controls = [rail.Case(m, "uniform", 0, p, ks[1]) for m in meshes for p in (1, 2)]
    lanes = [[control] + [rail.Case(m, "original", q, 1, k) for m in meshes for k in ks]
             for control, q in zip(controls, spec["offsets_cells"], strict=True)]
    return spec, parent, lanes


def receipt(folder, case, spec):
    stage = rail.checked(folder, case, spec)
    identity = dict(protocol_sha256=digest(PLAN), dispatcher_sha256=digest(Path(__file__)),
                    stage_sha256=digest(folder/"stage.json"))
    return stage, identity


def checked(folder, case, spec):
    stage, expected = receipt(folder, case, spec)
    if json.loads((folder/"extension.json").read_bytes()) != expected:
        raise ValueError(f"Unverified stage {case.name}")
    return stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--lane", type=int, choices=range(4), required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    import meep as mp
    if mp.__version__ != "1.35.0" or mp.count_processors() != 1:
        raise RuntimeError("Expected serial Meep 1.35.0")
    mp.verbosity(0)
    spec, _, lanes = experiment()
    args.root.mkdir(exist_ok=True, parents=True)
    print("Plan", digest(PLAN), "lane", args.lane, flush=True)
    for case in lanes[args.lane]:
        folder = args.root/case.name
        if args.resume and folder.exists():
            checked(folder, case, spec)
            continue
        folder.mkdir()
        print("Starting", case.name, flush=True)
        rail.acquire(mp, case, spec, folder)
        _, identity = receipt(folder, case, spec)
        with (folder/"extension.json").open("x") as handle:
            json.dump(identity, handle, indent=2)
        checked(folder, case, spec)


if __name__ == "__main__":
    main()
