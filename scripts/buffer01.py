"""Wider CPU controls at the native clock, in an isolated result directory per mesh."""
from time import perf_counter
START=perf_counter()
import gzip
import json
import os
from pathlib import Path
import resource
import shutil
import sys

from scripts.buffer_guide import HOME,check,d
from scripts import buffer_guide as w

PLAN=Path("docs/verification/buffer01.md")
ID="8ebfe551bf0423333a9bee507d4114badaa0474fa3499d5afcf3883e8216994e"


def baseline():
    base=PLAN.with_name("meep-buffer.json.gz")
    check(d.digest(PLAN)==ID and d.digest(base)=="bb9e1cb01c80b88bcad971655e06b21ab4280ecc59bd36ddcc8faa8d1273bf8e",
          "Unexpected registration")
    data=json.loads(gzip.decompress(base.read_bytes()))
    check(data["cuda_parity"] and data["mesh_pass"] and
          w.inputs()[44]==data["cases"]["44"]["cpu"]["identity"]["case"],"Wrong buffer worker")
    return data["cases"]


def case(r):
    prior=baseline()["44"]["cpu"]["identity"]["case"]
    if r in (40,44):
        return w.inputs()[r]
    check(r in (48,52),"resolution")
    return dict(prior,resolution=r,steps=36*r,name=f"wide01-{r}",study=ID,code=d.digest(Path(__file__)))


def directory(r,target):
    p=HOME/((case(r)["name"] if target=="cpu" else f"wide01-{r}")+"-"+target)
    check(p.absolute()==p.resolve(),"unexpected path")
    return p


def worker(c,target):
    check(len(os.sched_getaffinity(0))==1 and Path(sys.prefix)==Path(".local/meep-cuda").absolute(),
          "require pinned single-core Meep")
    key=d.identity(c,target)
    prior=baseline()["44"]["cpu"]["identity"]
    check(key==dict(prior,case=c,target=target),"different binary")
    return key


def acquire(r):
    check(r in (48,52) and os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    c=case(r)
    folder=directory(r,"cpu")
    key=worker(c,"cpu")
    free=dict(host=d.env.available_host_bytes()//2**20,disk=shutil.disk_usage(HOME).free//2**20)
    check(free["host"]>=12288 and free["disk"]>=8192,"insufficient capacity")
    if not folder.exists():
        folder.mkdir()
    else:
        check((folder/"restart.json").is_file() and not (folder/"record.json").exists(),"occupied")
    rec=w.solve(folder,key,"cpu",c)
    rec.update(free_mib=free,wall_s=perf_counter()-START,core=list(os.sched_getaffinity(0)),
               peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    d.atomic(folder/"record.json",rec)
    check(w.read(c,"cpu")==rec,"CPU replay")
    print(r,rec["wall_s"],rec["peak_kib"],flush=True)


if __name__=="__main__":
    acquire(int(sys.argv[1]))
