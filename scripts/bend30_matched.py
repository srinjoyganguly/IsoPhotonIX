"""Supplement after observing the t=144 DFT reductions, before any fit.

Retain all first-stop results. Only where the 153-patch run settles earlier,
replay from step 6144. Require its entire terminal DFT and convergence history
to repeat exactly. Continue to step 7681, the known original straight clock.
Retain all prior holdouts, thresholds and failure flags. Apply the same
review separately to these matched durations. No replacement or pooling.
"""
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

from scripts import review_bend30_distance as review

d = review.d
z,c = d.z,d.c
PIN = "e8d393a92d169db0e7969c2a20fc6d53a7ee25121639bf43eb03a21c15fdde4d"
OUT = d.HOME/"matched"


def extend(q):
    mp = c.solver()
    mp.verbosity(0)
    source = d.HOME/str(q)
    old = c.read(source/"stage.json")
    identity = d.key(q)
    if (c.sha(d.PLAN)!=PIN or old["key"]!=identity or old["raw"]!=c.sha(source/"fields.npz")
            or z.key(mp,q)!=d.parent(q)[1]["key"] or old["stage"]["steps"]>=7681
            or not c.parent.settled(old["stage"],24)):
        raise ValueError("Expected verified early stop")
    home = OUT/str(q)
    home.mkdir(parents=True,exist_ok=True)
    stamp = home/"supplement.json"
    code = c.sha(Path(__file__))
    if not stamp.exists():
        c.native.atomic_json(stamp,dict(code=code))
    if c.read(stamp)["code"]!=code:
        raise ValueError("Changed continuation")
    checkpoint = c.read(source/"checkpoint.json")
    if checkpoint["steps"]!=6144 or checkpoint["slot"]!="even":
        raise ValueError("Unexpected restart")
    for name in ("checkpoint.json","even.npz","even.h5"):
        if not (home/name).exists():
            os.link(source/name,home/name)
    api = z.Translation(mp,q)
    cfg = z.model(q)
    s,mon = c.native.build_simulation(api,cfg,3,24,True)
    z.check(mp,s,q,True)
    region = api.FluxRegion(center=mp.Vector3(-9.5,1.25),size=mp.Vector3(0,*cfg["aperture"]),direction=mp.X)
    mon[1] = s.add_flux(1/1.55,.04,3,region,decimation_factor=1)
    d.add(api,s,1.25,mon)

    class Exact:
        def __getattr__(self,k):
            return getattr(s,k)

        def run(self,*args,until):
            def stop(sim):
                step = sim.timestep()
                if step==old["stage"]["steps"]:
                    if not until(sim):
                        raise ValueError("Different convergence")
                    with np.load(source/"fields.npz") as a:
                        for k,v in c.data(sim,mon).items():
                            if a[k].tobytes()!=v.tobytes():
                                raise ValueError("Changed DFT "+k)
                    print("Repeated",step,flush=True)
                return step>=7681
            s.run(*args,until=stop)
    c.save(Exact(),mon,home,identity)
    s.reset_meep()


def report():
    info = review.report()
    original = d.HOME
    early = set()
    for q in (0,1):
        path = original/str(q)
        a = c.read(path/"stage.json")["stage"]
        if a["steps"]!=7681:
            early.add(str(q))
            b = c.read(OUT/str(q)/"stage.json")["stage"]
            if (c.read(OUT/str(q)/"supplement.json")["code"]!=c.sha(Path(__file__))
                    or b["steps"]!=7681 or b["resumes"][-1]!=6144 or
                    b["history"][:len(a["history"])]!=a["history"]):
                raise ValueError("Different prefix")
    class Cases:
        def __truediv__(self,name):
            return (OUT if name in early else original)/name
    d.HOME = Cases()
    try:
        result = review.report()
    finally:
        d.HOME = original
    result.update(supplement=c.sha(Path(__file__)),initial_supported=info["supported"])
    return result


if __name__=="__main__":
    if sys.argv[1] in ("0","1"):
        extend(int(sys.argv[1]))
    else:
        path = review.OUTPUT.with_name("circuit-bend30-matched.json.gz")
        raw = json.dumps(report(),allow_nan=False,separators=(",",":")).encode()
        if sys.argv[1]=="write":
            with path.open("xb") as f:
                f.write(gzip.compress(raw,mtime=0))
        elif gzip.decompress(path.read_bytes())!=raw:
            raise ValueError("Different time-matched result")
        print(raw.decode())
