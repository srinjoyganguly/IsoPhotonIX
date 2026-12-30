"""Close hardware records between finite guide extension windows.

Use the same registered host plans, admission ladder, worker and final reducer
as run_metric_lead. A process exit without a closed interval is an error even
when it left restorable fields. Keep that attempt separate for investigation.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter


def read(path):
    return json.loads(path.read_bytes())


def covered(native, stem, worker):
    rows = [read(p) for p in native.glob(stem+"-resource-*.json")]
    end = 0
    for rec in sorted(rows,key=lambda row:row["start_step"]):
        if (rec["start_step"]!=end or rec["end_step"]<=end or rec["worker_sha256"]!=worker
                or rec["telemetry"]["samples"]<2 or not rec["paused"]):
            raise ValueError("Missing, repeated or incompatible GPU interval")
        end=rec["end_step"]
    manifest=native/(stem+"-resume")/"resume.json"
    if end or manifest.exists():
        state=read(manifest)
        if state["end"]!=end or state["binding"]["worker_sha256"]!=worker:
            raise ValueError("Unobserved field checkpoint; retain this attempt separately")
    return end


def advance(root, study, windows):
    from scripts import run_metric_lead as run
    run.overlay(root)
    plan=read(root/"lead"/(study+"-preflight.json"))
    for role in ("reference","device"):
        if plan[role]["sources"]!=run.inputs(root,study,role):
            raise ValueError("Changed host preflight")
    if advance_role(root/"lead"/study, study, windows):
        run.main(root,study,True)


def advance_role(folder, study, windows):
    """Advance one role, or report that both have already been fully verified."""
    from scripts import metric_physical_study as studies
    from scripts.profile_finite_metric import main as profile
    from scripts.metric_native_checkpoint import durable_json,sha
    if type(windows) is not int or windows < 0 or folder.name != study:
        raise ValueError("Invalid study folder or window count")
    native,memory=folder/"native",folder/"memory"
    for path in (native,memory):
        path.mkdir(parents=True,exist_ok=True)
    ladder=(("compact",40),("compact",20),("tidy3d",40),("tidy3d",20))
    for a,b in zip(ladder,ladder[1:]):
        if not profile(memory,a,b,study):
            raise MemoryError("No admission")
    if windows==0:
        return
    for role in ("reference","device"):
        stem="tidy3d-mirror-y-20nm-"+role+"-run-gpu"
        path=native/(stem+".json")
        worker=sha(Path(__file__).with_name("measure_finite_metric.py"))
        if path.exists():
            m=read(path)
            telemetry=read(native/(stem+"-telemetry.json"))
            if (m["worker_sha256"]!=worker or m["physical_study"]!=study
                    or sha(path.with_suffix(".npz"))!=m["raw_sha256"]
                    or m["protocol_sha256"]!=sha(studies.module(study).PROTOCOL)
                    or sha(path)!=telemetry["native_report_sha256"]
                    or not telemetry["all_native_steps_observed"]
                    or read(folder/(role+"-wall.json"))["receipt_sha256"]!=sha(path)):
                raise ValueError("Different prior measurement")
            continue
        start=covered(native,stem,worker)
        print(study,role,"start",start,flush=True)
        t=perf_counter()
        subprocess.run([sys.executable,"-u","-B","-m","scripts.measure_finite_metric",
            "--geometry","tidy3d","--mesh-nm","20","--role",role,"--stage","run","--device","gpu",
            "--output",str(native),*studies.arguments(study),
            "--admission",str(memory/f"tidy3d-20nm-{role}-admission.json"),
            "--max-new-windows",str(windows)],check=True)
        elapsed=perf_counter()-t
        if not path.exists():
            end=covered(native,stem,worker)
        else:
            meta=read(path)
            end=meta["executed_steps"]
            report=read(native/(stem+"-telemetry.json"))
            if (not report["all_native_steps_observed"] or report["native_report_sha256"]!=sha(path)
                    or meta["performance"]["resumed_after_step"]!=start):
                raise ValueError("Unobserved work or restart mismatch")
            durable_json(folder/(role+"-wall.json"),
                         dict(receipt_sha256=sha(path),wall_seconds=elapsed,resumed_after_step=start))
        if end<=start:
            raise ValueError("No forward progress")
        resources=native/f"{stem}-resource-{start}-{end}.json"
        durable_json(folder/f"{role}-{start}-{end}-process.json",dict(start=start,end=end,wall_seconds=elapsed,
                    resources_sha256=sha(resources),driver_sha256=sha(Path(__file__))))
        print(study,role,"end",end,"process seconds",elapsed,flush=True)
        return
    return True


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("study",choices=("lead-wide","lead-fine"))
    p.add_argument("windows",type=int,help="0 profiles only. Otherwise one bounded batch in the next unfinished role.")
    a=p.parse_args()
    if a.windows<0:
        p.error("Window count must be nonnegative.")
    advance(a.root.resolve(),a.study,a.windows)
