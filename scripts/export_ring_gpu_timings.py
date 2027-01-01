"""Export measured acquisition costs from the loaded-ring and phase-section studies as a single CSV."""
import argparse
import csv
import gzip
import json
import io
import math
from pathlib import Path
import sys

if __package__:
    from .check_benchmark_manifest import PACKED, payload_bytes
else:
    from check_benchmark_manifest import PACKED, payload_bytes

EVIDENCE = Path(__file__).resolve().parents[1] / "docs" / "verification"
FIELDS = (
    "receipt", "stage", "acquisition_id", "device_kind", "nx", "ny", "nz", "cells",
    "spacing_um", "steps", "dt_seconds", "simulated_time_fs", "compile_seconds",
    "synchronized_step_seconds", "cuda_event_elapsed_seconds", "kernel_active_seconds",
    "wall_seconds", "wall_scope", "million_cell_steps_per_cuda_event_second",
)


def native_times(report, source):
    if source in ("bend-isolation.json.gz", "ring-junction.json.gz", "ring-arm.json.gz"):
        scope = {"ring-arm.json.gz":"complete arm displacement worker",
                 "ring-junction.json.gz":"complete single-junction worker",
                 "bend-isolation.json.gz":"complete short-pulse worker"}[source]
        for record in report["records"]:
            for entry in record["stages"]:
                stage = f"r{record['mesh']}-{entry['role']}"
                yield stage, entry["performance"], entry["worker_wall_seconds"], scope
        for entry in report["excluded"]:
            if entry.get("steps") == 0:  # Rejected source before propagation, retained in the receipt.
                continue
            yield entry["stage"], entry["performance"], entry["worker_wall_seconds"], (entry["reason"] if source=="ring-arm.json.gz" else "excluded empty aperture")
    elif source == "ring-directional-cuts.json.gz":
        for record in report["records"]:
            for entry in record["stages"]:
                stage = f"r{record['mesh']}-{entry['role']}"
                yield stage, entry["performance"], entry["wall_s"], "complete observer process"
    elif source == "loaded-ring-x-registration.json":
        for stage, entry in report["native_acquisitions"].items():
            yield stage, entry["performance"], entry["wall_s"], "native through field export"
    elif source == "loaded-ring-direction.json":
        names = {
            "acquisition_id": "id", "device_kind": "device", "grid_shape": "grid_shape",
            "cells": "cells", "steps": "steps", "spacing_um": "spacing_um", "dt_seconds": "dt_seconds",
            "simulated_time_fs": "simulated_duration_fs", "compile_seconds": "compilation_s",
            "synchronized_step_seconds": "synchronized_stepping_s", "cuda_event_elapsed_seconds": "cuda_s",
            "kernel_active_seconds": "kernel_active_s",
        }
        for stage, entry in report["timing"].items():
            yield stage, {name: entry[key] for name, key in names.items()}, entry["wall_s"], "native stage"
    elif source in ("ring-smooth-control.json", "ring-gentle-control.json"):
        for family, group in report["families"].items():
            for stage,entry in group["timing"].items():
                if source=="ring-gentle-control.json" and stage=="ref":
                    continue  # Same native ref pulse as the stronger section; verified in rows().
                yield f"{family}-{stage}", entry, entry["worker_wall_s"], "complete worker process"
    elif source in ("ring-vertical-device.json","ring-vertical-r20-device.json","ring-matched-wall-device.json","ring-matched-wall-r24-device.json","ring-r28-device.json","ring-r24-duration.json","ring-frequency-azimuth-original.json","ring-frequency-azimuth-revised.json"):
        for stage,entry in report["native_timings"].items():
            yield stage,entry,entry["wall_s"],entry["wall_scope"]
    elif source=="ring-phase-holdout.json":
        for stage,entry in report["native_timings"].items():
            yield stage,entry,entry["worker_wall_s"],"complete worker process"
    elif source=="ring-upper-response.json":
        for stage, entry in report["new_native_timings"].items():
            yield stage, entry, entry["worker_wall_s"], "complete worker process"


def rows(base):
    seen = set()
    original={}
    sources=["loaded-ring-x-registration.json", "loaded-ring-direction.json", "ring-upper-response.json",
             "ring-smooth-control.json", "ring-gentle-control.json"]
    sources.extend(v for v in ("ring-phase-holdout.json","ring-vertical-device.json","ring-vertical-r20-device.json","ring-matched-wall-device.json","ring-matched-wall-r24-device.json","ring-r28-device.json","ring-r24-duration.json","ring-frequency-azimuth-original.json","ring-frequency-azimuth-revised.json") if (base/v).is_file())
    sources.extend(["ring-directional-cuts.json.gz","bend-isolation.json.gz","ring-junction.json.gz","ring-arm.json.gz"])
    for source in sources:
        # Keep the original receipt ID in the published CSV.
        packed = source+".gz"
        relative = "verification/"+packed
        data = (payload_bytes(base/packed,relative)
                if relative in PACKED and (base/packed).is_file() else (base/source).read_bytes())
        report = json.loads(gzip.decompress(data) if source.endswith(".gz") else data)
        if source in ("ring-smooth-control.json","ring-gentle-control.json"):
            for family,group in report["families"].items():
                entry=group["timing"]["ref"]
                identity=entry["acquisition_id"],entry["field_sha256"],entry["full_timing_receipt_sha256"]
                if source=="ring-smooth-control.json":
                    original[family]=identity
                elif original.get(family)!=identity:
                    raise ValueError(f"Reused {family} control differs from the original acquisition.")
        for stage, perf, wall, scope in native_times(report, source):
            identity = perf["acquisition_id"]
            shape = perf["grid_shape"]
            cells, steps, elapsed = perf["cells"], perf["steps"], perf["cuda_event_elapsed_seconds"]
            if not identity or identity in seen:
                raise ValueError(f"Missing or duplicate acquisition identity in {source}/{stage}")
            if (len(shape) != 3 or cells != math.prod(shape) or steps <= 0 or not math.isfinite(elapsed)
                    or elapsed <= 0 or not math.isclose(steps * perf["dt_seconds"] * 1e15, perf["simulated_time_fs"])):
                raise ValueError(f"Inconsistent native clock or grid in {source}/{stage}")
            seen.add(identity)
            yield dict(receipt=source, stage=stage, nx=shape[0], ny=shape[1], nz=shape[2],
                       wall_seconds=wall, wall_scope=scope, million_cell_steps_per_cuda_event_second=cells*steps/elapsed/1e6,
                       **{k: perf[k] for k in FIELDS if k in perf and k not in ("wall_seconds","wall_scope")})


def export(base, stream):
    measured = list(rows(base))
    writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(measured)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="CSV destination. Defaults to standard output.")
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    args = parser.parse_args()
    if args.output:
        buffer=io.StringIO()
        export(args.evidence,buffer)
        args.output.write_text(buffer.getvalue(),encoding="utf-8",newline="")
    else:
        export(args.evidence, sys.stdout)
