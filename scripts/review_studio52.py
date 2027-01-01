"""Certify the one 52-cell/µm clock from two CLI runs and an installed Studio replay."""
import argparse
import gzip
import json
from pathlib import Path
import resource
import zipfile

import numpy as np

from backend.study_queue import admission_thresholds
from scripts import fine52 as fine, review_dense_studio as studio
from scripts.review_dense_studio import m, old, read, require as need, sha

d = fine.d
PLAN = fine.PLAN.with_name("meep-52-studio.md")
BASE = PLAN.with_name("meep-52.json.gz")
BROWSER = Path("frontend/browser-studio52.cjs")
FIRST = Path("datasets/overnight-1230/fine52-first")
GRID = [416,208,208]


def configuration():
    return m.parse_study(dict(m.example3d().model_dump(),device="gpu",solver="meep",
                              resolution=52,duration_fs=18/.299792458)).model_dump()


def capacity(cfg,free):
    study = m.parse_study(cfg).estimate()
    limits = admission_thresholds(cfg,study)
    need(study["grid"]==GRID and study["estimated_steps"]==1872
         and limits=={"host":22290,"gpu":11520,"disk":4096}
         and d.env.capacity_ok(free,tuple(GRID)) and all(
             free["device" if k=="gpu" else k]>=n for k,n in limits.items()),"Insufficient capacity")
    return limits


def timing(t,backend,wall):
    need(0<t["cuda_event_elapsed_seconds"]<=wall<300 and backend["backend_steps"]==1872
         and backend["uploads"]==backend["downloads"]==1 and backend["fallback_steps"]==0
         and backend["allow_cpu_fallback"] is False and backend["name"]=="cuda","Bad native clock or target")
    return fine.review.gpu_clock(dict(timing=t,backend=backend,wall_s=wall),52)


def control():
    need(sha(PLAN)=="4632be70a42b5b1c802cdb0c866c57940f45d9163c5df0b0e415f5f529e66f89"
         and sha(BASE)=="e49ae2547590fbf946eee8cbcd2ed6afde927943d8ea72ca84073d8379b58d47"
         and sha(FIRST/"record.json")=="f35393c43b5c4fcf11077e7fb7e8f9b663ef1074874ef56773e40238eeb397ee",
         "Unregistered CPU or protocol")
    prior = json.loads(gzip.decompress(BASE.read_bytes()))
    case = fine.case()
    cpu, gpu = prior["cpu"], prior["gpu"]
    earlier = read(FIRST/"record.json")
    path = d.HOME/"fine52-cpu"
    device = d.HOME/"fine52-gpu"
    d.compare(cpu,gpu)
    tests = [v for group in prior["mesh"].values() for v in group.values()]
    need(prior["mesh_pass"] is True and len(tests)==12 and all(v["passed"] and
         max(v["trace"],v["mean_square"])<=.05 for v in tests),"Signed profile comparisons")
    for row,folder,target in ((earlier,FIRST,"cpu"),(cpu,path,"cpu"),(gpu,device,"gpu")):
        need(read(folder/"record.json")==row and row["identity"]["target"]==target
             and row["steps"]==1872 and row["dt_fs"]==cpu["dt_fs"]
             and row["arrays"]==d.inspect(folder,52)==cpu["arrays"],"Different native control")
    need(cpu["identity"]["case"]==case==gpu["identity"]["case"] and
         earlier["actual"]==cpu["actual"]=="cpu" and not earlier["backend"] and not cpu["backend"]
         and sha(device/"board.csv")==gpu["board_sha256"],"Different solver")
    def load(k):
        return np.load(path/(k+".npy"),mmap_mode="r",allow_pickle=False)
    fields = np.stack([load(k).T.astype(np.float32) for k in ("Ex","Ey","Ez")])
    arrays = dict(fields=fields, field=fields[1], epsilon=load("Dielectric").T.astype(np.float32),
                  **{k+"_um":load(k) for k in "xyz"})
    expected,peak = m.inspect(arrays,GRID)
    return dict(case=case,steps=1872,dt_fs=cpu["dt_fs"],expected=expected,downstream=peak,
                receipt=sha(path/"record.json"),first=sha(FIRST/"record.json"),backend=gpu["backend"],
                native_id=timing(gpu["timing"],gpu["backend"],gpu["wall_s"]))


def trials(home,launch):
    cpu = control()
    ids = {cpu["native_id"]}
    cfg, rows = configuration(), []
    pins = dict(plan=sha(PLAN),prior=sha(BASE),script=sha(Path(__file__)),comparison=sha(Path(old.__file__)),
                worker=sha(Path(m.slab.__file__)),trial=sha(Path(m.__file__)))
    implementation = None
    for n in (1,2):
        path = home/("cli"+str(n))
        fresh = not path.exists()
        receipt, marker = path/"receipt.json",path/"peak.json"
        if fresh:
            need(launch, "Missing trial. Use --launch only after hardware admission")
            capacity(cfg, d.env.check_cuda_capacity(home))
        else:
            need(receipt.is_file() and marker.is_file(), "Incomplete trial")
        rec = m.trial(path, cfg, str(old.WORKER), dict(**pins, cpu=cpu["receipt"]))
        if fresh:
            m.write(marker, dict(kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                                 receipt=sha(receipt)))
        peak = read(marker)
        need(peak["receipt"]==sha(receipt), "Different peak record")
        board = [v.split(",") for v in (path/"board.csv").read_text().splitlines()]
        need(len(board)==rec["samples"]>=2 and {v[0] for v in board}=={"0"}
             and max(int(v[2]) for v in board)==rec["peak_board_mib"], "Invalid board trace")
        baseline = int(board[0][2])
        verdict = old.compare(cpu, rec, baseline, peak["kib"])
        free = read(path/"gpu/metadata.json")["free_mib"]
        implementation = implementation or rec["implementation_snapshot"]
        ident = timing(rec["performance"],rec["backend"],rec["wall_s"])
        need(verdict["passed"] and rec["backend"]==cpu["backend"] and implementation==rec["implementation_snapshot"]
             and ident and ident not in ids, "Invalid application trial")
        ids.add(ident)
        rows.append(dict(**verdict, peak=sha(marker), free=free, required=capacity(cfg, free),
                         **{k:rec[k] for k in ("backend","wall_s","performance","device","actual_device",
                            "peak_board_mib","board_sha256","samples","metadata_sha256","arrays_sha256",
                            "time_steps","actual_duration_fs","versions")}))
    return dict(**pins,control=cpu,trials=rows,implementation=implementation),ids


def installed(folder, app, ids):
    cpu = app["control"]
    cfg = configuration()
    jobs = list((folder/"state/runs").glob("*/job.json"))
    cancel, = [path for path in jobs if read(path)["status"]=="cancelled"]
    finish, = [path for path in jobs if read(path)["status"]=="completed"]
    job = read(finish)
    need(len(jobs)==2 and job["config"]==cfg==read(cancel)["config"]
         and not (cancel.parent/"arrays.npz").exists() and not read(cancel).get("result")
         and "evolving the full vector Maxwell fields" in (cancel.parent/"worker.log").read_text()
         and 0<job["host_memory_observation"]["max_observed_kernel_hwm_kib"]<4096*1024
         and 0<job["elapsed_s"]<300, "Missing active cancellation or successful retry")
    server = (folder/"server.log").read_text()
    for path, status, routes in ((cancel,409,("volume","reproduce")),
            (finish,200,("volume","passport","slice?plane=xz&index=104&component=Ey","reproduce"))):
        for route in routes:
            need(f'GET /api/jobs/{path.parent.name}/{route} HTTP/1.1" {status}' in server,
                 "Missing "+route)
    replay, package = folder/"replay", folder/"studio.zip"
    with zipfile.ZipFile(package) as z:
        need(len(set(z.namelist()))==len(z.namelist()), "Duplicate member")
        for name in z.namelist():
            path = replay/name
            need(path.absolute()==path.resolve() and path.resolve().is_relative_to(replay.resolve())
                 and path.read_bytes()==z.read(name), "Modified export")
    manifest = read(replay/"bundle-manifest.json")
    result = read(finish.parent/"metadata.json")
    need(set(z.namelist())==set(manifest["files"])|{"bundle-manifest.json"}
         and manifest["kind"]=="executable-study" and manifest["snapshot_origin"]=="run_time"
         and manifest["implementation_snapshot"]==result["implementation_snapshot"]
         and manifest["recorded_versions"]==result["versions"] and job["result"]==result
         and job["project"]==read(replay/"project-origin.json")
         and job["project"]["sha256"]==sha(replay/"project.json")
         and read(replay/"project.json")==read(finish.parent/"project.json")
         and read(replay/"config.json")==cfg==read(finish.parent/"config.json"), "Export provenance")
    for name,entry in manifest["files"].items():
        path = replay/name
        need(path.stat().st_size==entry["size_bytes"] and sha(path)==entry["sha256"],"Member "+name)
    checks = studio.verify_replays(folder)
    ref = replay/"reference"
    need((ref/"metadata.json").read_bytes()==(finish.parent/"metadata.json").read_bytes()+b"\n"
         and sha(ref/"arrays.npz")==sha(finish.parent/"arrays.npz"), "Different reference")
    resources=[studio.memory(p) for p in (folder,folder/"python",folder/"notebook")]
    driver=sha(Path(__file__).with_name('run_studio52.py'))
    for sample in resources:
        capacity(cfg,sample["prior_free"])
        need(sample["driver_sha256"]==driver, "Different Studio or replay driver")
    need(resources[0]["export_sha256"]==sha(package) and resources[0]["browser_sha256"]==sha(BROWSER),
         "Different export or browser routine")
    runs = []
    for i, path in enumerate((finish.parent, ref, *(c.parent for c in checks))):
        meta = read(path/"metadata.json")
        need(meta["config"]==cfg and m.native_target_matches(cfg,meta) and meta["time_steps"]==1872
             and meta["implementation_snapshot"]["sha256"]==app["implementation"]["sha256"],
             "Different implementation or target")
        m.verify_implementation(path, meta["implementation_snapshot"])
        with np.load(path/"arrays.npz",allow_pickle=False) as data:
            raw = dict(data)
            fields, peak = m.inspect(raw,GRID)
            if i==0:
                for plane, normal, j, cut in (("xy","z",104,np.s_[104,:,:]),
                        ("xz","y",104,np.s_[:,104,:]), ("yz","x",208,np.s_[:,:,208])):
                    section = read(folder/(plane+".json"))
                    need(np.min(section["field"])<0<np.max(section["field"]) and section["plane"]==plane and section["component"]=="Ey"
                         and section["index"]==j and section["coordinate_um"]==raw[normal+"_um"][j]
                         and np.array_equal(section["u_um"],raw[plane[0]+"_um"])
                         and np.array_equal(section["v_um"],raw[plane[1]+"_um"])
                         and all(np.array_equal(section[k],raw[k][cut]) for k in ("field","epsilon")),
                         "Wrong signed section")
            del raw
        need(fields==cpu["expected"] and peak==cpu["downstream"], "Different fields")
        need(meta["meep_backend"]==cpu["backend"] and meta["versions"]["meep"]=="1.37.0", "Backend mismatch")
        t = meta["performance"]
        key = timing(t,meta["meep_backend"],resources[(0,0,1,2)[i]]["wall_s"])
        if i!=1:
            need(key and key not in ids and t["platform"]=="gpu" and t["steps"]==1872
                 and 0<t["cuda_event_elapsed_seconds"]<300, "Stale or missing CUDA execution")
            ids.add(key)
        runs.append(dict(metadata=sha(path/"metadata.json"), arrays=sha(path/"arrays.npz"),
                         performance=t, backend=meta["meep_backend"], free=meta["free_mib"],
                         required=capacity(cfg, meta["free_mib"])))
    return dict(browser=sha(BROWSER), config=cfg, build=read(folder/"build.json")["artifacts"],
                cancelled=sha(cancel), retry=sha(finish), elapsed_s=job["elapsed_s"],
                worker=job["host_memory_observation"], package=sha(package), checks=[sha(c) for c in checks],
                resources=resources,
                cuts={k:sha(folder/(k+".json")) for k in ("xy","xz","yz")},
                order="Studio, exported reference, Python, notebook. Each matches native CPU.",
                runs=runs)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home",type=Path)
    p.add_argument("output",type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--launch",action="store_true")
    mode.add_argument("--studio",type=Path)
    args = p.parse_args()
    app,ids = trials(args.home,args.launch)
    if args.studio:
        app["installed"] = installed(args.studio,app,ids)
    need(len(ids)==(6 if args.studio else 3),"Wrong acquisition count")
    studio.direct.save(args.output,app)
    print("Verified independent CUDA acquisitions including offline control",len(ids))
