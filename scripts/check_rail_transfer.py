"""Challenge the fixed mesh-pair estimate with two new FEM wavelength controls."""
import argparse
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
from math import pi, sqrt
import os
from pathlib import Path
import resource

from scripts import review_rail_refinement as review
from scripts.measure_rail_refinement import PLAN, ARCHIVE, digest, experiment, rail

TRANSFER = PLAN.with_name("circuit-rail-transfer-protocol.json")


def control(path, wave, case, acquire):
    layers, span, flip = case
    cfg = dict(wavelength_um=wave, cells_over_height=layers, span_um=span, flipped_diagonal=flip,
               protocol_sha256=digest(TRANSFER), worker_sha256=digest(Path(__file__)), target="CPU")
    checksum = path.with_suffix(".sha256")
    if acquire and not path.exists():
        from scripts.check_measured_corners_fem import solve
        row = solve(.5, .25, layers, span, flip, 2, top=.5, wavelength=wave,
                    core=3.48, cladding=1.45, guess=3.475)
        data = {**cfg, **row, "affinity": sorted(os.sched_getaffinity(0)),
                "versions": {p: version(p) for p in ("femwell", "scikit-fem", "numpy", "scipy")},
                "peak_KiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        with path.open("x") as handle:
            json.dump(data, handle, allow_nan=False)
        with checksum.open("x") as handle:
            handle.write(digest(path))
    row = json.loads(path.read_bytes())
    if (any(row[k] != v for k, v in cfg.items()) or digest(path) != checksum.read_text()
            or len(row["affinity"]) != 1 or row["element_order"] != 2
            or row["versions"]["femwell"] != "0.1.12" or row["versions"]["scikit-fem"] != "12.0.2"):
        raise ValueError("Changed FEM control")
    print(path.name, row["neff"], row["elapsed_s"], flush=True)
    return dict(**row, sha256=digest(path))


def forward(f, ks, wave):
    # Solve the local quadratic in u=(k-k_mid)/dk using the increasing root.
    if not (f[0] < f[1] < f[2] and f[0] < 1/wave < f[2]
            and abs(ks[0]+ks[2]-2*ks[1]) < 1e-12):
        return None
    a, b, c = (f[2]+f[0])/2-f[1], (f[2]-f[0])/2, f[1]-1/wave
    u = -2*c/(b+sqrt(b*b-4*a*c))
    return wave*(ks[1]+u*(ks[2]-ks[0])/2) if -1 < u < 1 else None


def assess(spec, parent, rows, controls, wave):
    first, *later = controls
    ref = review.reference(later, first["neff"])
    valid = ref["passed"] and review.reference(controls[:-1], later[-1]["neff"])["passed"]
    target = ref["index"] if valid else None
    fixed = dict(parent["fixed"], wavelength_um=wave)
    k = fixed["k_cycles_per_um"]
    spec = dict(spec, meshes_per_um=[36, 40, 44, 48])
    _, indices = review.recover(rows, spec, dict(parent, fixed=fixed))
    for r in indices:
        samples = [rows[rail.Case(r["mesh"], "original", r["offset_cells"], 1, u)] for u in k]
        r["forward"] = forward([s["fits_per_um"][0][1] for s in samples], k, wave)
    scale = 2*pi*spec["length_um"]/wave
    limit = parent["gates"]["travel_phase_error_at_19um_rad"]

    def scores(method):
        n = {(r["mesh"], r["offset_cells"]): r[method] if r["eligible"] else None for r in indices}
        # r36 starts the new comparison. No predecessor test at the left boundary.
        n.update({(32, q): None for q in spec["offsets_cells"]})
        raw, diagnostic = review.compare(n, target, spec, scale, limit)
        return {**{k: v for k, v in raw.items() if not k.startswith("mesh/32-")},
                **{"paired/"+k: v for k, v in diagnostic["comparisons"].items()}}

    primary = scores("index")
    changes = {name: [k for k, v in scores(name).items() if v["passed"] != primary[k]["passed"]]
               for name in ("forward", "chord")}
    matched = [v["passed"] for k, v in primary.items() if k.startswith("paired/") and "40-44" not in k]
    return dict(wavelength_um=wave, controls=controls, maximum_FEM_change=ref["maximum_change"],
                reference=target, indices=indices, comparisons=primary, changes=changes,
                matched_pass=all(v is True for v in matched))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--acquire", action="store_true")
    mode.add_argument("--output", type=Path)
    args = p.parse_args()
    plan = json.loads(TRANSFER.read_bytes())
    spec, parent, _ = experiment()
    if (digest(PLAN) != plan["refinement_sha256"] or digest(Path(review.__file__)) != plan["review_sha256"]
            or args.acquire and len(os.sched_getaffinity(0)) != 1):
        raise ValueError("Control or affinity mismatch")
    folder = args.root/"transfer"
    if args.acquire:
        folder.mkdir(exist_ok=True)
    else:
        prior = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
        native = {**prior["native"], **review.reduce(args.root)["native"]}
        rows = {rail.Case(**r["case"]): r for r in native.values()}
    bands = []
    for wave in plan["wavelength_um"]:
        cases = [control(folder/f"{wave}-{i}.json", wave, c, args.acquire)
                 for i, c in enumerate(plan["fem_layers_span_um_flip"])]
        if not args.acquire:
            bands.append(assess(spec, parent, rows, cases, wave))
    if bands:
        raw = sorted(r["raw_sha256"] for c, r in rows.items()
                     if c.mesh >= 36 and c.domain in ("original", "uniform"))
        study = dict(protocol_sha256=digest(TRANSFER), bands=bands,
                     sorted_trace_hashes_sha256=sha256("".join(raw).encode()).hexdigest(),
                     both_matched_pass=all(b["matched_pass"] for b in bands))
        data = json.dumps(study, separators=(",", ":"), allow_nan=False, sort_keys=True)
        with args.output.open("xb") as stream:
            stream.write(gzip.compress((data+"\n").encode(), mtime=0))


if __name__ == "__main__":
    main()
