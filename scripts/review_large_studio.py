"""Audit installed browser results and detached Studio exports against the original direct control."""
import argparse
import gzip
import json
from pathlib import Path
import zipfile

import numpy as np

from scripts.check_large_guides import PLAN, control, guide, m, require, sha


def read(p):
    return json.loads(p.read_bytes())


def report(folder):
    qa = folder/"qa"
    profile = qa/"studio"
    records = list((profile/"state/runs").glob("*/job.json"))
    cancelled, = [p for p in records if read(p)["status"]=="cancelled"]
    finished, = [p for p in records if read(p)["status"]=="completed"]
    job = read(finished)
    case = read(PLAN)["cases"][-1]
    cfg = guide(case)
    expected = control(folder,case)
    proof = folder/"results.json.gz"
    info = json.loads(gzip.decompress(proof.read_bytes()))
    require(sha(proof)==sha(PLAN.with_name("meep-large.json.gz")) and info["cases"][-1]["cpu"]==expected,
            "Different CPU controls")
    require(len(records)==2 and read(cancelled)["config"]==job["config"]==cfg
            and not read(cancelled).get("result"),"Expected cancellation and retry on identical inputs")
    require(job["elapsed_s"]<300 and job["host_memory_observation"]["max_observed_kernel_hwm_kib"]<4096*1024,
            "Unexpected time or resident size")
    package = profile/"studio.zip"
    replay = folder/"studio-replay"
    with zipfile.ZipFile(package) as z:
        for name in z.namelist():
            require((replay/name).read_bytes()==z.read(name),"Modified bundle")
    server = (profile/"server.log").read_text()
    for endpoint in ("volume","passport","slice?plane=xz&index=64&component=Ey","reproduce"):
        require(f'GET /api/jobs/{job["id"]}/{endpoint} HTTP/1.1" 200' in server,"Missing "+endpoint)
    runs = sorted((replay/"output").glob("*/reproduction-check.json"))
    require(len(runs)==2 and "passed" in (profile/"python.log").read_text(),"Need both replays")
    all_paths = [finished.parent,replay/"reference",*(p.parent for p in runs)]
    rows = []
    for output in all_paths:
        meta = read(output/"metadata.json")
        snap = meta["implementation_snapshot"]
        require(meta["config"]==cfg and m.native_target_matches(cfg,meta)
                and snap["sha256"]==info["implementation"]["sha256"],"Different executable study")
        m.verify_implementation(output,snap)
        with np.load(output/"arrays.npz") as data:
            arrays,signal = m.inspect(dict(data),[256,128,128])
        require(arrays==expected["expected"] and signal==expected["downstream"],"Different arrays")
        rows.append(dict(metadata=sha(output/"metadata.json"),arrays=sha(output/"arrays.npz"),
                         steps=meta["time_steps"],backend=meta["meep_backend"],
                         acquisition=meta["performance"]["acquisition_id"],free=meta["free_mib"]))
    # The exporter appends one LF to its JSON members. Verify exactly this transformation.
    require((replay/"reference/metadata.json").read_bytes()==(finished.parent/"metadata.json").read_bytes()+b"\n"
            and dict(rows[0],metadata=rows[1]["metadata"])==rows[1]
            and len({r["acquisition"] for r in rows})==3,"Repeated or stale execution")
    for check in runs:
        result = read(check)
        require(all(result[k] is True for k in ("all_arrays_exact","actual_target_preserved","passed",
                "versions_match","recorded_implementation_preserved")),"Failed reproduction")
    recheck = folder/"starter-recheck"
    repeat = read(recheck/"record.json")
    require(all(repeat[k]==expected[k] for k in ("protocol","driver","worker","case","steps","version","device","arrays"))
            and repeat["arrays"]==sha(recheck/"arrays.npz"),"Different repeat control")
    return dict(script=sha(Path(__file__)),browser=sha(Path("frontend/browser-native-guide.cjs")),trials=sha(proof),
                cpu_recheck=repeat,first_cpu_within_300=expected["wall_s"]<300,repeat_cpu_within_300=repeat["wall_s"]<300,
                package=sha(package),cancelled=sha(cancelled),retry=sha(finished),backend=rows[0]["backend"],
                wall_s=job["elapsed_s"],peak_kib=job["host_memory_observation"]["max_observed_kernel_hwm_kib"],
                order="Studio, exported reference, Python, notebook. All six arrays exact vs direct CPU.",
                runs=rows,replays=[sha(p) for p in runs])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    print(json.dumps(report(p.parse_args().folder),separators=(",",":"),allow_nan=False))
