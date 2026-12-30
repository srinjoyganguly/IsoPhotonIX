"""Audit the installed r40 Studio, including cancellation and two fresh exports."""
import argparse
import gzip
import json
from pathlib import Path
import zipfile

import numpy as np

from scripts import review_dense_guides as direct

sha, require, old = direct.sha, direct.require, direct.old
m = old.m


def read(path):
    return json.loads(path.read_bytes())


def memory(folder):
    report = read(folder/"sample.json")
    path = folder/"board.csv"
    rows = [line.split(",") for line in path.read_text().splitlines()]
    used = [int(r[2]) for r in rows]
    delta = max(used)-used[0]
    require({r[0] for r in rows} == {"0"} and len(used) == report["samples"] >= 2
            and report["peak_board_mib"] == max(used) and report["board_sha256"] == sha(path)
            and 0 < delta < 4096 and 0 < report["rss_kib"] < 4096*1024
            and 0 < report["wall_s"] < 300 and report["status"] == 0, "Resource or telemetry gate")
    return dict(**report, board_delta_mib=delta)


def verify_replays(folder):
    replay = folder/"replay"
    paths = sorted((replay/"output").glob("*/reproduction-check.json"))
    require(len(paths)==2 and paths[0].parent.name in (folder/"python/trial.log").read_text(),
            "Expected Python and notebook executions")
    cells = read(folder/"notebook/executed.ipynb")["cells"]
    original = read(replay/"study.ipynb")["cells"]
    require([(c["cell_type"], "".join(c["source"])) for c in cells] ==
            [(c["cell_type"], "".join(c["source"])) for c in original], "Modified notebook")
    code = [c for c in cells if c["cell_type"]=="code"]
    require(code and [c["execution_count"] for c in code]==list(range(1,len(code)+1))
            and all(o["output_type"]!="error" for c in code for o in c["outputs"])
            and paths[1].parent.name in json.dumps(cells), "Incomplete notebook execution")
    for path in paths:
        data = read(path)
        require(all(data[k] is True for k in ("passed","all_arrays_exact","physical_results_passed",
                "requested_target_preserved","actual_target_preserved","reference_target_verified",
                "metadata_config_preserved","versions_match","recorded_implementation_preserved")),
                "Failed replay")
    return paths


def audit(folder):
    home = direct.d.HOME
    app = home/"application.json.gz"
    native = home/"standalone.json.gz"
    base = json.loads(gzip.decompress(native.read_bytes()))
    qualified = json.loads(gzip.decompress(app.read_bytes()))
    # This audit must never launch a missing solve. Check all four checkpoints
    # before entering the registered resume path.
    for case in direct.d.CASES.values():
        for n in (1,2):
            trial = home/(case["name"]+"-app"+str(n))
            require(all((trial/path).is_file() for path in ("receipt.json","peak.json","gpu/metadata.json",
                    "gpu/arrays.npz","board.csv")), "Missing application trial")
    require(sha(native)==sha(direct.d.PLAN.with_name("meep-dense-standalone.json.gz"))==qualified["prior"]
            and qualified["passed"] is True and qualified==direct.application(base), "Changed app controls")
    cpu = base["cases"][-1]
    cfg = old.guide(cpu["case"])
    records = list((folder/"state/runs").glob("*/job.json"))
    cancel, = [f for f in records if read(f)["status"]=="cancelled"]
    finish, = [f for f in records if read(f)["status"]=="completed"]
    job = read(finish)
    require(len(records)==2 and job["config"]==cfg==read(cancel)["config"]
            and not read(cancel).get("result") and cancel.parent.name!=finish.parent.name
            and "evolving the full vector Maxwell fields" in (cancel.parent/"worker.log").read_text()
            and not (cancel.parent/"arrays.npz").exists(), "Expected native cancellation and clean retry")
    require(0<job["elapsed_s"]<300 and 0<job["host_memory_observation"]["max_observed_kernel_hwm_kib"]<4096*1024,
            "Worker time or memory")
    server = (folder/"server.log").read_text()
    for record, status, endpoints in (
            (cancel,409,("volume","reproduce")),
            (finish,200,("volume","passport","slice?plane=xz&index=80&component=Ey","reproduce"))):
        for endpoint in endpoints:
            require(f'GET /api/jobs/{record.parent.name}/{endpoint} HTTP/1.1" {status}' in server,
                    "Missing response "+endpoint)
    package = folder/"studio.zip"
    replay = folder/"replay"
    with zipfile.ZipFile(package) as archive:
        require(len(set(archive.namelist()))==len(archive.namelist()), "Duplicate ZIP member")
        for name in archive.namelist():
            file = replay/name
            require(file.absolute()==file.resolve() and file.resolve().is_relative_to(replay.resolve())
                    and file.read_bytes()==archive.read(name), "Modified export")
    checks = verify_replays(folder)
    ref = replay/"reference"
    require((ref/"metadata.json").read_bytes()==(finish.parent/"metadata.json").read_bytes()+b"\n"
            and sha(ref/"arrays.npz")==sha(finish.parent/"arrays.npz"), "Changed reference")
    ids = {r["performance"]["acquisition_id"] for case in qualified["cases"] for r in case["trials"]}
    ids.update(c["gpu"]["timing"]["acquisition_id"] for c in base["cases"])
    require(len(ids)==6, "Prior acquisitions")
    rows = []
    for i,run in enumerate((finish.parent,ref,*(p.parent for p in checks))):
        meta = read(run/"metadata.json")
        snapshot = meta["implementation_snapshot"]
        require(meta["config"]==cfg and m.native_target_matches(cfg,meta)
                and meta["time_steps"]==1440 and snapshot["sha256"]==qualified["implementation"]["sha256"],
                "Different source or target")
        m.verify_implementation(run,snapshot)
        with np.load(run/"arrays.npz") as data:
            arrays, peak = m.inspect(dict(data),[320,160,160])
        require(arrays==cpu["expected"] and peak==cpu["downstream"], "Different fields")
        ident = meta["performance"]["acquisition_id"]
        if i!=1:
            require(ident and ident not in ids,"Stale acquisition")
            ids.add(ident)
        rows.append(dict(metadata=sha(run/"metadata.json"), arrays=sha(run/"arrays.npz"),
                         performance=meta["performance"], free=meta["free_mib"], backend=meta["meep_backend"]))
    return dict(script=sha(Path(__file__)), browser=sha(Path("frontend/browser-dense-guide.cjs")),
                application=sha(app), build=read(folder/"build.json")["artifacts"], config=cfg,
                cancelled=sha(cancel), retry=sha(finish), elapsed_s=job["elapsed_s"],
                worker=job["host_memory_observation"], package=sha(package), checks=[sha(p) for p in checks],
                order="Studio, exported reference, Python, notebook. Six exact arrays each against native CPU.",
                resources=[memory(d) for d in (folder,folder/"python",folder/"notebook")],
                runs=rows, implementation=qualified["implementation"]["sha256"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("output",type=Path)
    a = parser.parse_args()
    direct.save(a.output,audit(a.folder))
