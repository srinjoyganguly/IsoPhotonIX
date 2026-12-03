"""Independently compare the reported experimental limits for five measured silicon wavelengths."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import tomllib

from backend.material_comparison import compare_optical_tables

ROOT = Path(__file__).resolve().parents[1]
CSV_SHA = "ee9d64f6f801b2786657075d6d12e1b4e8acb094b657ea46132b60a2870aed9b"
META_SHA = "7e284c23ae0d8b3b91c6ce4c36f1c118b347948a82d52b481b028345065f36cc"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assess(csv_path, metadata):
    if (digest(csv_path), digest(metadata)) != (CSV_SHA, META_SHA):
        raise ValueError("Supply the pinned LupoLab table and metadata from the registered revision.")
    meta = tomllib.loads(metadata.read_text())
    table = next(entry for entry in meta["datasets"] if entry["id"] == "k_100")
    if table["uncertainty"]["level"] != "not stated" or not table["uncertainty"]["column"]:
        raise ValueError("The source no longer uses the registered experimental error convention.")
    excluded = {float(k) for k in table["excluded_rows"]}
    with csv_path.open() as stream:
        entries = {float(row["x"]): row for row in csv.DictReader(stream)}
    directory = ROOT/"docs/verification"
    schinke = json.loads((ROOT/"examples/material-fit/silicon-295K.json").read_bytes())
    jellison = json.loads((directory/"material-fit-independent-silicon.json").read_bytes())
    report = compare_optical_tables(schinke, jellison)["published_uncertainty"]
    inputs_reversed = compare_optical_tables(jellison, schinke)["published_uncertainty"]
    assert report["rows"] == inputs_reversed["rows"]
    jellison["k"][0] += .00001
    assert "published_uncertainty" not in compare_optical_tables(jellison, schinke)
    checks = []
    for r in report["rows"]:
        nm = r["wavelength_nm"]
        source = entries[nm]
        k, u = float(source["value"]), float(source["sigma"])
        if (k,u) != (r["jellison_central_k"], r["jellison_propagated_k_limit"]):
            raise ValueError("A packaged central value or error limit differs from the transcription.")
        if (nm not in excluded) != r["independent_of_oxide_calibration"]:
            raise ValueError("The oxide calibration exclusion differs from the source record.")
        # Compare centre distances and half-widths independently of the endpoint calculation.
        for bounds, key in [(r["schinke_k_interval_295K"], "gap_between_reported_limits_295K"),
                            (r["conditional_k_envelope_293_to_303K"], "gap_under_temperature_sensitivity")]:
            a,b = bounds
            d = max(0., abs(k-(a+b)/2) - ((b-a)/2 + u))
            if not math.isclose(d,r[key],abs_tol=1e-15):
                raise ValueError("Independent interval arithmetic failed.")
        checks.append({k:r[k] for k in ("wavelength_nm","jellison_central_k","jellison_propagated_k_limit",
                      "schinke_k_interval_295K","jellison_k_interval","independent_of_oxide_calibration",
                      "gap_between_reported_limits_295K","gap_under_temperature_sensitivity")})
    return dict(protocol_sha256=digest(directory/"silicon-paired-error-limits-protocol.json"),
                table_sha256=CSV_SHA, source_record_sha256=META_SHA, uncertainty_level=table["uncertainty"]["level"],
                independent_wavelengths=report["independent_wavelengths"],
                independent_with_overlapping_limits_295K=report["independent_with_overlapping_limits_295K"],
                independent_central_values_confirmed=True, altered_data_withholds_claim=True, reversed_order_agrees=True,
                measurements=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with args.output.open("x") as output:
        json.dump(assess(args.csv,args.metadata),output,indent=2,allow_nan=False)
        output.write("\n")
