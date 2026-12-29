"""Change the onset and thickness of the native transverse stretch independently."""
import argparse
import fcntl
import json
import os
from pathlib import Path

from scripts import check_lossy_balance as prior
from scripts import measure_open_vector_modes as native

RULE = prior.RULE.with_name("vector-lossy-padding-protocol.json")
ARMS = ((3.,.4), (3.5,.65), (3.5,.4), (4.,.65), (3.,0.))
KS = (0.,.001)
MESH = (40,56)
RUNS = [(r,i) for r in MESH for i in range(5)] + [(40,5)]


def spec(r,i,k):
    w,p = ARMS[3 if i==5 else i]
    n = int(w*r)
    params = dict(wavelength_um=1.55, background_index=[native.CLAD,0.], pml_um=p, guess_index=1.8,
                  mode_count=1, single_mode_refinement=True, grid=[n,n], span_um=[w,w])
    if i!=5:
        params["mirror_sector"]="even-odd"
    return f"r{r}-arm{i}-k{k}",dict(size_um=[.5,.22],index=[native.CORE,k]),params


def pins():
    for path,digest in json.loads(RULE.read_bytes())["pins"].items():
        if prior.digest(Path(path))!=digest:
            raise ValueError("Source changed: "+path)


def acquire(root,lane):
    pins()
    if len(os.sched_getaffinity(0))!=1:
        raise ValueError("Pin each lane to one CPU.")
    root.mkdir(parents=True,exist_ok=True)
    with (root/f".lane{lane}").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tag=root/f"start-{lane}.json"
        start=dict(protocol=prior.digest(RULE),source=prior.digest(Path(__file__)),cpu=min(os.sched_getaffinity(0)))
        if not tag.exists():
            with tag.open("x") as f:
                json.dump(start,f)
        if json.loads(tag.read_bytes())!=start:
            raise ValueError("Different lane, protocol or worker.")
        for r,i in RUNS:
            name,guide,params=spec(r,i,KS[lane])
            stage=root/name
            if stage.exists() and not (stage/"receipt.json").exists():
                raise ValueError(f"Incomplete stage {stage}.")
            native.acquire(root,name,guide,params)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("lane",type=int,choices=(0,1))
    args=parser.parse_args()
    acquire(args.root,args.lane)
