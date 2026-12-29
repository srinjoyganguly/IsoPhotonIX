"""Capture matched layered and unbounded strip controls on one CPU per lane."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from scripts import measure_open_vector_modes as native
from scripts.check_lossy_balance import digest

RULE=Path("docs/verification/vector-outgoing-protocol.json")
GRIDS=(40,56)
WIDTHS=(500,460)
K=(0.,.001)


def check():
    for source,h in json.loads(RULE.read_bytes())["pins"].items():
        if digest(Path(source))!=h:
            raise ValueError("Changed input "+source)


def settings(w,r,k):
    return dict(size_um=[w/1000,.22],index=[native.CORE,k]),dict(
        wavelength_um=1.55,background_index=[native.CLAD,0.],guess_index=1.8,mode_count=1,
        span_um=[3.,3.],grid=[3*r,3*r],pml_um=.4,single_mode_refinement=True,mirror_sector="even-odd")


def capture(root,lane,method):
    check()
    cpu,=os.sched_getaffinity(0)
    k=K[lane]
    root.mkdir(parents=True,exist_ok=True)
    with (root/f".{method}-{lane}").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for w in WIDTHS:
            for r in GRIDS:
                stage=root/f"{method}-{w}-{r}-{k}"
                if stage.exists() and not (stage/"receipt.json").is_file():
                    raise ValueError(f"Preserve incomplete stage {stage}")
                if method=="layer":
                    native.acquire(root,stage.name,*settings(w,r,k))
                    continue
                from scripts import outgoing_strip as solve
                config=dict(width_nm=w,r=r,k=k,cpu=cpu,numpy=np.__version__,protocol=digest(RULE),
                            worker=digest(Path(__file__)),solver=digest(Path(solve.__file__)))
                record=stage/"receipt.json"
                path=stage/"fields.npz"
                if record.exists():
                    row=json.loads(record.read_bytes())
                    if row["config"]!=config or row["fields"]!=digest(path):
                        raise ValueError("Different outgoing stage")
                    continue
                stage.mkdir()
                start=perf_counter()
                summary,arrays=solve.mode(w,r,k)
                wall=perf_counter()-start
                with path.open("xb") as stream:
                    np.savez_compressed(stream,**arrays)
                row=dict(config=config,fields=digest(path),wall_s=wall,**summary,
                         peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                with record.open("x") as stream:
                    json.dump(row,stream,allow_nan=False)
                print(stage.name,row["index"],wall,row["peak_KiB"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("method",choices=("layer","open"))
    p.add_argument("lane",type=int,choices=(0,1))
    a=p.parse_args()
    capture(a.root,a.lane,a.method)
