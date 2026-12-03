"""Verify the NVIDIA physical identity, measured native time window and every exported field."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.review_sheet_two_band import sha


def review(source, exports):
    folders = list((exports/"output").glob("*/metadata.json"))
    if len(folders) != 1:
        raise ValueError("Expected exactly one independently executed GPU notebook result.")
    original = json.loads((source/"metadata.json").read_bytes())
    checks = json.loads((exports/"replay-checks.json").read_bytes())
    outputs = {"python": exports/"executed-python", "notebook": folders[0].parent}
    timings = {"original": original["performance"]}
    matched = {}
    with np.load(source/"arrays.npz",allow_pickle=False) as reference:
        if len(reference.files)!=25:
            raise ValueError("The signed native source lacks the full field and clock arrays.")
        for kind, root in outputs.items():
            stage = json.loads((root/"metadata.json").read_bytes())
            source_settings=json.loads((source/"config.json").read_bytes())
            if json.loads((root/"config.json").read_bytes())!=source_settings:
                raise ValueError("A GPU replay changed the registered physical source.")
            if stage["modal_time_window"]!=original["modal_time_window"]:
                raise ValueError("The exported physical window changed.")
            timings[kind] = stage["performance"]
            with np.load(root/"arrays.npz",allow_pickle=False) as result:
                if set(result.files)!=set(reference.files):
                    raise ValueError("The exported GPU field inventory differs.")
                matched[kind] = {k: bool(np.array_equal(reference[k],result[k])) for k in reference.files}
    clocks = all(t["platform"]=="gpu" and "3080 Ti" in t["device_kind"] and t["cells"]==629856
                 and t["steps"]==1039 and t["cuda_event_elapsed_seconds"]>0 for t in timings.values())
    ids = {t["acquisition_id"] for t in timings.values()}
    return dict(source_archive_sha256=sha(source/"arrays.npz"),source_config_sha256=sha(source/"config.json"),
        native_timings=timings,exact_field_and_clock_arrays=matched,portable_comparison=checks,
        product_python_sha256=sha(exports/"study.py"), product_notebook_sha256=sha(exports/"study.ipynb"),
        measured_window=original["modal_time_window"], passed=bool(clocks and len(ids)==3
            and all(all(v.values()) for v in matched.values()) and all(v["passed"] and v["all_arrays_exact"] for v in checks.values())),
        scope="Three independent native NVIDIA acquisitions of the same signed odd-mode guide. Both portable formats executed the complete Maxwell run and its independent comparison.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","exports","output"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args();report=review(a.source,a.exports)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    if not report["passed"]:
        raise SystemExit("An NVIDIA field, clock, native platform or source-bound replay failed.")
