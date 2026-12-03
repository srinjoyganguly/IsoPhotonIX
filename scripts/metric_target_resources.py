"""Retain observed global GPU memory for every completed or intentionally paused native interval."""
import json

from scripts.metric_native_checkpoint import durable_json, sha


def continue_from(directory, stem):
    manifest = directory / (stem + "-resume") / "resume.json"
    return int(json.loads(manifest.read_bytes())["end"]) if manifest.exists() else 0


def record(directory, stem, start, paused, resources):
    if paused:
        manifest = directory / (stem + "-resume") / "resume.json"
        state = json.loads(manifest.read_bytes())
        end = int(state["end"])
        identity = state["binding"]["worker_sha256"]
    else:
        native = directory / (stem + ".json")
        report = json.loads(native.read_bytes())
        end = int(report["executed_steps"])
        identity = report["worker_sha256"]
    path = directory / f"{stem}-resource-{start}-{end}.json"
    if end < start or path.exists():
        raise ValueError("Unexpected duplicate or reversed device interval.")
    result = dict(start_step=start, end_step=end, worker_sha256=identity,
                  paused=paused, telemetry=resources)
    durable_json(path, result)
    if paused:
        return
    intervals = []
    for candidate in directory.glob(stem + "-resource-*.json"):
        row = json.loads(candidate.read_bytes())
        if row["worker_sha256"] != identity or row["telemetry"]["initial"]["name"] != resources["initial"]["name"]:
            raise ValueError("Inconsistent worker or GPU in resource history.")
        intervals.append(dict(**row, receipt_sha256=sha(candidate)))
    intervals.sort(key=lambda row: row["start_step"])
    covered, gaps = 0, []
    for row in intervals:
        if row["start_step"] < covered:
            raise ValueError("Overlapping resource intervals.")
        if row["start_step"] > covered:
            gaps.append([covered, row["start_step"]])
        covered = row["end_step"]
    if covered != end:
        raise ValueError("GPU telemetry does not reach the final native step.")
    combined = dict(initial=intervals[0]["telemetry"]["initial"],
                    global_peak_mib=max(row["telemetry"]["global_peak_mib"] for row in intervals),
                    samples=sum(row["telemetry"]["samples"] for row in intervals))
    final = directory / (stem + "-telemetry.json")
    if final.exists():
        raise FileExistsError(final)
    durable_json(final, dict(native_report_sha256=sha(native), telemetry=combined,
                            intervals=intervals, missing_intervals=gaps, all_native_steps_observed=not gaps))
