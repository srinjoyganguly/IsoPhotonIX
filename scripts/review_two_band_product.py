"""Check signed two-band GUI evidence and both independently executed portable results."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from scripts.review_sheet_two_band import sha


def product(data, *, final_cycles=False):
    browser_file="final-window-studio-reopened.json" if final_cycles else "studio-local.json"
    store="final-window-browser-data" if final_cycles else "browser-data"
    case="r18-b2-positive-final10" if final_cycles else "r18-b2-positive"
    ui=json.loads((data/browser_file).read_bytes());identity=ui.pop("private_job_id")
    if not re.fullmatch("[0-9a-f]{32}",identity):raise ValueError("The private browser run identity is invalid.")
    run=data/store/"runs"/identity
    if (ui["modal_rows"]!=16 or not ui["native_values_crosschecked"] or not ui["unsupported_solver_change_rejected"]
        or ui["external_requests"] or ui["page_errors"]):
        raise ValueError("The signed native field tables or local-only Studio workflow were not verified.")
    local=json.loads((run/"metadata.json").read_bytes())
    expected=json.loads((data/case/"config.json").read_bytes())
    if json.loads((run/"config.json").read_bytes())!=expected:raise ValueError("Studio and the independent native wide-guide fixture differ.")
    reference=data/case/"arrays.npz"
    with np.load(run/"arrays.npz") as a,np.load(reference) as b:
        if set(a.files)!=set(b.files):raise ValueError("The two physical native field archives have different contents.")
        equality={k:bool(np.array_equal(a[k],b[k])) for k in a.files}
        error={k:float(np.linalg.norm((a[k]-b[k]).ravel())/max(np.linalg.norm(b[k].ravel()),np.finfo(float).tiny)) for k in a.files if not equality[k]}
    exports=data/("export-final-cycles-studio" if final_cycles else "export-studio");nb=list((exports/"output").glob("*/metadata.json"))
    if len(nb)!=1:raise ValueError("Expected one complete exported notebook run.")
    replay=json.loads((exports/"replay-checks.json").read_bytes())
    timings=dict(studio=local["performance"],exported_python=json.loads((exports/"executed-python/metadata.json").read_bytes())["performance"],
                 exported_notebook=json.loads(nb[0].read_bytes())["performance"])
    clocks=(len({r["acquisition_id"] for r in timings.values()})==3 and
            all(r["platform"]=="cpu" and r["synchronized_step_seconds"]>0 and r["steps"]==1039 for r in timings.values()))
    result=dict(procedure_sha256=sha(Path(__file__)),browser=ui,independent_native_archive_sha256=sha(reference),gui_fields_sha256=sha(run/"arrays.npz"),
        independent_matching_arrays=equality,independent_relative_l2_for_nonidentical_arrays=error,
        native_timings=timings,portable_replay=replay,
        all_product_checks_pass=bool(clocks and max(error.values(),default=0.)<=1e-5 and
            all(r["passed"] and r["all_arrays_exact"] and r["physical_clock_preserved"] for r in replay.values())))

    if final_cycles:
        selection=json.loads((data/"final-window-selector.json").read_bytes())
        if (ui["measured_window"]!=local["modal_time_window"] or selection["requested_and_saved_cycles"]!=8
                or not selection["invalid_cycle_rejected"] or selection["external_requests"] or selection["page_errors"]):
            raise ValueError("The measured GUI acquisition interval did not survive editing and reopening.")
        result["window_selector_browser"]=selection
        result["saved_native_interval"]=local["modal_time_window"]
        result["independent_worker_exports"]=json.loads((data/"export-final-cycles/replay-checks.json").read_bytes())
        clocks=[r["acquisition_id"] for r in timings.values()]
        for directory in [data/case,data/"export-final-cycles/executed-python",*list((data/"export-final-cycles/output").glob("*/"))]:
            clocks.append(json.loads((directory/"metadata.json").read_bytes())["performance"]["acquisition_id"])
        result["native_cpu_acquisition_ids"]=clocks
        result["all_product_checks_pass"]=bool(result["all_product_checks_pass"] and len(set(clocks))==6
            and all(v["passed"] and v["all_arrays_exact"] for v in result["independent_worker_exports"].values())
            and all(equality.values()) and len(equality)==25)
    return result



if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--final-cycles",action="store_true")
    a=p.parse_args();out=product(a.data,final_cycles=a.final_cycles);a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    if not out["all_product_checks_pass"]:raise SystemExit("The native signed two-band product checks failed.")
