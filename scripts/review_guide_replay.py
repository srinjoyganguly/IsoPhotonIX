"""Compare public-facing editable Studio runs, signed fields and standalone numerical exports."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts.loaded_ring_x_registration import digest


def load_gui(data,file):
    with ZipFile(data/file) as z:
        m=json.loads(z.read("metadata.json"));config=json.loads(z.read("config.json"))
        with np.load(io.BytesIO(z.read("arrays.npz")),allow_pickle=False) as a: arrays=dict(a)
    return config,m,arrays


def replay_metrics(path):
    record=json.loads(path.read_bytes())
    graded=record["arrays"]["arrays.npz"]
    return dict(report_sha256=digest(path),all_arrays_exact=record["all_arrays_exact"],
        all_arrays_pointwise_passed=record["all_arrays_pointwise_passed"],total_arrays=len(graded),
        maximum_errors={k:v["max_abs_error"] for k,v in graded.items() if not v["exact"]},
        equal_times=all(v["exact"] for v in record["recorded_physical_times"].values()),
        requested_rtol=record["rtol"],requested_atol=record["atol"],actual_target=record["actual_device"],
        qualified=record["passed"])


def run(data,previous):
    cfg,mp,plus=load_gui(data,"gui-plus.zip");neg,mn,minus=load_gui(data,"gui-minus.zip")
    s=neg["experiment"]["sources"][0]
    if s["amplitude"]!=-1 or cfg["experiment"]["sources"][0]["amplitude"]!=1:
        raise ValueError("Expected opposite native source amplitudes.")
    s["amplitude"]=1.
    if cfg!=neg:raise ValueError("Additional geometry or source parameters changed.")
    residual={}
    for k in ("fields","monitor_EH","modal_amplitudes"):
        residual[k]=float(np.linalg.norm(plus[k]+minus[k])/max(np.linalg.norm(plus[k]),1e-25))
    if not np.any(plus["fields"]) or mp["actual_device"]!="CPU" or mn["actual_device"]!="CPU":
        raise ValueError("The two UI runs must have native measurable fields.")
    notebooks=list((data/"studio-replay"/"output").glob("*/reproduction-check.json"))
    if len(notebooks)!=1:raise ValueError("Select the single completed original Studio-bundle notebook replay.")
    files={"Python":data/"studio-python"/"reproduction-check.json","Jupyter":notebooks[0]}
    for i in (2,3,4):
        files[f"Python independent worker {i}"]=data/f"studio-python-{i}"/"reproduction-check.json"
    replays={name:replay_metrics(path) for name,path in files.items()}
    old=replay_metrics(previous)
    if old["qualified"] or any((r["requested_rtol"],r["requested_atol"])!=(old["requested_rtol"],old["requested_atol"]) for r in replays.values()):
        raise ValueError("Preserve the observed failed run and the original tolerances.")
    if any(m.get("native_reduction_threads")!=1 for m in (mp,mn)):
        raise ValueError("Studio jobs did not use the single-thread native reduction.")
    nb=json.loads((data/"studio-executed.ipynb").read_bytes())
    code=[c for c in nb["cells"] if c["cell_type"]=="code"]
    if not all(c["execution_count"] is not None for c in code) or any(o["output_type"]=="error" for c in code for o in c["outputs"]):
        raise ValueError("Notebook cells did not all execute successfully.")
    gui={}
    for name,source in (("positive","studio-result.json"),("negative","studio-negative.json")):
        row=json.loads((data/source).read_bytes())
        if len(row["actual_rendered_rows"])!=8 or row["external_requests"] or row["page_errors"] or not row["project_settings_round_trip"]:
            raise ValueError("The native browser journey did not qualify.")
        gui[name]={k:row[k] for k in ("planes","source_count","bands","row_sha256","page_errors","external_requests")}
    return dict(source_sha256=digest(Path(__file__)),browser=gui,gui_archive_hashes={k:digest(data/k) for k in ("gui-plus.zip","gui-minus.zip","studio-bundle.zip")},
        previous_two_thread_notebook_failure=old,native_reduction_threads=1,signed_relative_residual=residual,replays=replays,notebook_code_cells=len(code),
        qualified=bool(max(residual.values())<=1e-6 and all(row["qualified"] for row in replays.values())),
        scope="Two real editable Studio runs with identical parameters except the signed launch amplitude. Positive Studio result supplied both the Python and notebook replay references. Absolute runtime paths, temporary project files and native fields remain local.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("previous_failed_notebook",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.data,a.previous_failed_notebook),indent=2,allow_nan=False)+"\n")
