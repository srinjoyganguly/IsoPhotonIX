"""Audit the two registered buffer presets, their CLI trials and installed Studio export.

Fresh CUDA solves are opt-in. For replay, verify the raw controls in PyMeep
with review_buffer_guide first, then use the controller for this audit.
"""
import argparse
import gzip
import json
from pathlib import Path
import resource
import zipfile

import numpy as np

from backend.study_queue import admission_thresholds
from scripts import review_buffer_guide as native, review_dense_studio as studio

w, d = native.w, native.d
sha, need, old, m, read = studio.sha, studio.require, studio.old, studio.m, studio.read
BASE = w.PLAN.with_name("meep-buffer.json.gz")
BROWSER = Path("frontend/browser-buffer.cjs")
NATIVE_DIGEST = "bb9e1cb01c80b88bcad971655e06b21ab4280ecc59bd36ddcc8faa8d1273bf8e"


def control(c, row):
    r = c["resolution"]
    cpu = row["cpu"]
    native.clock(row["gpu"], r)
    d.compare(cpu, row["gpu"])
    for target, key in (("cpu","receipt"), ("gpu","standalone")):
        folder = w.HOME/(c["name"]+"-"+target)
        rec = row[target]
        need(sha(folder/"record.json")==row[key] and read(folder/"record.json")==rec
             and rec["identity"]["case"]==c and rec["identity"]["target"]==target
             and rec["steps"]==36*r and rec["arrays"]==w.inspect(folder,r), "Changed direct run")
    need(sha(folder/"board.csv")==row["gpu"]["board_sha256"], "Board record")
    folder = w.HOME/(c["name"]+"-cpu")
    def load(k):
        return np.load(folder/(k+".npy"), mmap_mode="r", allow_pickle=False)
    fields = np.stack([load(k).T.astype(np.float32) for k in ("Ex","Ey","Ez")])
    arrays = dict(fields=fields, field=fields[1], epsilon=load("Dielectric").T.astype(np.float32),
                  **{k+"_um":load(k) for k in "xyz"})
    expected, peak = m.inspect(arrays,[8*r,9*r//2,4*r])
    return dict(case=c, steps=cpu["steps"], dt_fs=cpu["dt_fs"], expected=expected,
                downstream=peak, receipt=row["receipt"])


def capacity(config, free):
    limits = admission_thresholds(config, m.parse_study(config).estimate())
    need(d.env.capacity_ok(free) and all(free["device" if k=="gpu" else k]>=v
         for k,v in limits.items()), "Insufficient application capacity")
    return limits


def timing(t,backend,wall,r):
    need(0<t["cuda_event_elapsed_seconds"]<=wall<300, "No native CUDA events")
    return native.clock(dict(timing=t,backend=backend,wall_s=wall),r)


def trials(report, launch):
    cases = w.inputs()
    fine=read(w.d.HOME/"fine44-cpu/record.json")
    need(sha(BASE)==NATIVE_DIGEST and report["cases"]["44"]["original"]==
         "e3c62f28ee3b941dd1e0cddcee6fbd8cfb99a5d18f9fe9c03f17ea24e331d1ac"
         and report["cases"]["44"]["original"]==sha(w.d.HOME/"fine44-cpu/record.json")
         and fine["steps"]==1584 and report["cases"]["44"]["receipt"]==sha(w.HOME/"buffer44-cpu/record.json")
         and report["cases"]["44"]["cpu"]==read(w.HOME/"buffer44-cpu/record.json")
         and report["plan"]==w.SHA and report["review"]==sha(Path(native.__file__))
         and report["mesh_pass"] is True and report["cuda_parity"] is True
         and set(report["metrics"])=={"mesh-36-40","mesh-36-44","mesh-40-44","width-36","width-40","width-44"}
         and all(set(group)=={"axis","1.0","1.5","2.0"} and all(v["passed"] is True
         and max(v["trace"],v["mean_square"])<=.05 for v in group.values())
         for group in report["metrics"].values()), "Missing native approval")
    controls = [control(cases[r],report["cases"][str(r)]) for r in w.NATIVE]
    ids = {report["cases"][str(r)]["gpu"]["timing"]["acquisition_id"] for r in w.NATIVE}
    need(len(ids)==2, "Non-independent controls")
    pins = dict(prior=sha(BASE), script=sha(Path(__file__)), comparison=sha(Path(old.__file__)),
                worker=sha(Path(m.slab.__file__)), trial=sha(Path(m.__file__)))
    results, implementation = [], None
    for cpu in controls:
        cfg, rows = old.guide(cpu["case"]), []
        for n in (1,2):
            path = w.HOME/(cpu["case"]["name"]+"-app"+str(n))
            fresh = not path.exists()
            receipt, marker = path/"receipt.json",path/"peak.json"
            if fresh:
                need(launch, "Missing trial. Use --launch only after hardware admission")
                capacity(cfg, d.env.check_cuda_capacity(w.HOME))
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
            ident = timing(rec["performance"],rec["backend"],rec["wall_s"],cfg["resolution"])
            need(verdict["passed"] and implementation==rec["implementation_snapshot"]
                 and ident and ident not in ids, "Invalid application trial")
            ids.add(ident)
            rows.append(dict(**verdict, peak=sha(marker), free=free, required=capacity(cfg, free),
                             **{k:rec[k] for k in ("backend","wall_s","performance","device","actual_device",
                                "peak_board_mib","board_sha256","samples","metadata_sha256","arrays_sha256",
                                "time_steps","actual_duration_fs","versions")}))
        results.append(dict(**cpu, trials=rows))
    return dict(**pins, cases=results, implementation=implementation), ids


def installed(folder, app, ids):
    cpu = app["cases"][-1]
    cfg = old.guide(cpu["case"])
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
            (finish,200,("volume","passport","slice?plane=xz&index=90&component=Ey","reproduce"))):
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
    runs = []
    for i, path in enumerate((finish.parent, ref, *(c.parent for c in checks))):
        meta = read(path/"metadata.json")
        need(meta["config"]==cfg and m.native_target_matches(cfg,meta) and meta["time_steps"]==1440
             and meta["implementation_snapshot"]["sha256"]==app["implementation"]["sha256"],
             "Different implementation or target")
        m.verify_implementation(path, meta["implementation_snapshot"])
        with np.load(path/"arrays.npz",allow_pickle=False) as data:
            raw = dict(data)
            fields, peak = m.inspect(raw,[320,180,160])
            if i==0:
                for plane, normal, j, cut in (("xy","z",80,np.s_[80,:,:]),
                        ("xz","y",90,np.s_[:,90,:]), ("yz","x",160,np.s_[:,:,160])):
                    section = read(folder/(plane+".json"))
                    need(section["plane"]==plane and section["component"]=="Ey"
                         and section["index"]==j and section["coordinate_um"]==raw[normal+"_um"][j]
                         and np.array_equal(section["u_um"],raw[plane[0]+"_um"])
                         and np.array_equal(section["v_um"],raw[plane[1]+"_um"])
                         and all(np.array_equal(section[k],raw[k][cut]) for k in ("field","epsilon")),
                         "Wrong signed section")
            del raw
        need(fields==cpu["expected"] and peak==cpu["downstream"], "Different fields")
        t = meta["performance"]
        key = timing(t,meta["meep_backend"],resources[(0,0,1,2)[i]]["wall_s"],40)
        if i!=1:
            need(key and key not in ids and t["platform"]=="gpu" and t["steps"]==1440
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
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--launch", action="store_true")
    mode.add_argument("--studio", type=Path)
    args=parser.parse_args()
    app,ids = trials(json.loads(gzip.decompress(BASE.read_bytes())),args.launch)
    if args.studio:
        app["installed"] = installed(args.studio,app,ids)
    studio.direct.save(args.output,app)
    print("Validated CUDA acquisitions",len(ids))
