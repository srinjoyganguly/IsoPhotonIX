"""Retrospective 635–840 nm sensitivity after the reserved fit. No new holdout claim."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import tomllib
from zipfile import ZipFile

import numpy as np

from scripts.check_silicon_reserved import (
    DOC, PROTOCOL, ROOT, challenge, checked, digest, grade, predict, readings, table,
)
from scripts.qualify_paired_silicon_limits import META_SHA


def assess(yaml, paired, metadata, archive):
    plan = json.loads(PROTOCOL.read_bytes())
    target = plan["diagnostic_nm"]
    old = ROOT / "examples/material-fit/jellison-room-temperature.json"
    base = json.loads(checked(old, plan["sources"][old.name]))
    data = table(yaml, base, plan["sources"]["jellison-source.yml"], range(635, 841, 5), paired)
    observed = readings(data)
    meta = tomllib.loads(checked(metadata, META_SHA))
    record = next(r for r in meta["datasets"] if r["id"] == "k_100")
    skip = sorted(int(float(w)) for w in record["excluded_rows"])
    protocol = DOC / "silicon-experimental-uncertainty-protocol.json"
    if digest(archive) != json.loads(protocol.read_bytes())["sources"]["source_sha256"]:
        raise ValueError("Source absorption archive changed.")
    with ZipFile(archive) as z:
        rows = z.read("alphaSi_data.txt").decode("latin1").splitlines()
    alpha = {int(w): (float(a), float(u)) for line in rows if len(line.split()) == 3
             for w, a, u in [line.split()] if w.isdigit()}
    with paired.open() as stream:
        k = {int(float(r["x"])): (float(r["value"]), float(r["sigma"])) for r in csv.DictReader(stream)}
    intervals = {}
    for nm in plan["reserved_nm"] + target:
        j, limit = k[nm]
        if observed[nm][1] != j or nm in skip:
            raise ValueError("Unmatched Jellison k or calibration wavelength.")
        if nm in alpha:
            a, percent = alpha[nm]
            s = a * nm * 1e-7 / (4 * math.pi)
            gap = max(0., abs(s - j) - limit - s * percent / 100)
            intervals[nm] = dict(schinke_k=s, expanded_percent=percent, jellison_limit=limit, gap=gap)
    if set(intervals) != set(plan["reserved_nm"] + target) or skip != list(range(765, 806, 5)):
        raise ValueError("Incomplete control grid.")
    # ISFH reports alpha at 5 nm spacing. The n,k transcription is only every 10 nm.
    primary = DOC / "silicon-reserved.json.gz"
    fresh = json.loads(gzip.decompress(primary.read_bytes()))["reserved"]
    if fresh["nm"] != plan["reserved_nm"]:
        raise ValueError("Different holdout grid.")
    for i, nm in enumerate(fresh["nm"]):
        row = intervals[nm]
        for key in ("fixed", "refined", "linear"):
            difference = abs(fresh[key]["predicted_nk"][i][1] - row["schinke_k"])
            row[key + "_k_pass"] = difference <= min(.0005, .15 * row["schinke_k"])
    tests = {}
    for label, remove in (("retained", []), ("excluded", skip)):
        model, fit = challenge(data, target + remove)
        if set(fit["trained_nm"]).intersection(plan["reserved_nm"] + target):
            raise ValueError("Holdout contamination.")
        tests[label] = dict(fit=fit, diagnostic=grade([observed[w] for w in target],
                            predict(model, np.array(target) / 1000)))
    if set(tests["retained"]["fit"]["trained_nm"]) - set(skip) != set(tests["excluded"]["fit"]["trained_nm"]):
        raise ValueError("Removing calibration rows changed the remaining split.")
    return dict(scope=__doc__, reserved_sha256=digest(primary), excluded_nm=skip, target_nm=target, intervals=intervals, arms=tests,
                script_sha256=digest(Path(__file__)), metadata_sha256=META_SHA, isfh_sha256=digest(archive))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("yaml", "paired", "metadata", "archive", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    result = assess(args.yaml, args.paired, args.metadata, args.archive)
    with args.output.open("xb") as stream:
        stream.write(gzip.compress(json.dumps(result, indent=2, allow_nan=False).encode() + b"\n", mtime=0))
    print(result)
