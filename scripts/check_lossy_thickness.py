"""Extend the absorbing-layer sweep after the first observed sign reversal."""
import argparse
import fcntl
import json
import os
from pathlib import Path

from scripts import check_lossy_padding as base

RULE=base.RULE.with_name("vector-lossy-thickness-protocol.json")
EXTRA=((4.,.9),(4.5,1.15),(4.5,.9))
RUNS=((40,6),(40,7),(40,8),(56,6))


def spec(r,i,k):
    if i<6:
        return base.spec(r,i,k)
    w,p=EXTRA[i-6]
    _,guide,params=base.spec(r,0,k)
    params.update(span_um=[w,w],pml_um=p,grid=[int(r*w)]*2)
    return f"r{r}-arm{i}-k{k}",guide,params


def check():
    base.pins()
    if base.prior.digest(base.RULE)!=json.loads(RULE.read_bytes())["parent"]:
        raise ValueError("Different parent.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("lane",type=int,choices=(0,1))
    a=parser.parse_args()
    check()
    lock=(a.root/f".lane{a.lane}").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    session=json.loads((a.root/f"start-{a.lane}.json").read_bytes())
    if os.sched_getaffinity(0)!={session["cpu"]}:
        raise ValueError("Different CPU.")
    k=base.KS[a.lane]
    for r,i in RUNS:
        name,g,p=spec(r,i,k)
        stage=a.root/name
        if stage.exists() and not (stage/"receipt.json").exists():
            raise ValueError(f"Incomplete stage {stage}.")
        base.native.acquire(a.root,name,g,p)

