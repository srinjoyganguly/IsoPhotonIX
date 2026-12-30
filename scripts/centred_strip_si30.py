"""Two-pass Tidy3D. Read native modal fields only after the entire second pass."""
import argparse
import gzip
import json
import os
from pathlib import Path

import numpy as np
from scripts import tensor_strip_si30 as t

s = t.s
PLAN = t.PLAN.with_name("strip-si30-centred-protocol.json")
PIN = "2e0c66ee9319a96f7ae96d37c132c2c7781f79be960db49d2bcdb4997fd3f64c"


def samples(home, tag, spec, seed=None, create=False):
    record, path = home/(tag+".json"), home/(tag+".npy")
    if create and not record.exists():
        measure, fields = t.solve(*spec[-5:])
        with path.open("xb") as f:
            np.save(f,fields,allow_pickle=False)
        with record.open("x") as f:
            json.dump(dict(spec=spec,fields=s.sha(path),**measure),f,allow_nan=False)
        print(tag, flush=True)
    key = s.sha(record)
    row = json.loads(record.read_bytes())
    if ((seed is not None and key!=seed) or row["spec"]!=spec or row["fields"]!=s.sha(path)
        or len(row["tensors"])!=3 or any(not(abs(a-.11)<=1e-12 and 0<=d<=2e-5) for a,d in row["tensors"])):
        raise ValueError("Invalid component samples")
    z = np.array([complex(*v) for v in row["neff"]])
    fields = np.load(path,allow_pickle=False)
    if z.shape!=(2,) or fields.shape!=(2,4,81,49) or not (np.isfinite(z).all() and np.isfinite(fields).all()):
        raise ValueError("Incomplete pair")
    return key,z,fields


def run(raw, home, ref, create):
    core = PLAN.with_name("strip-si30-core.json.gz")
    p = json.loads(PLAN.read_bytes())
    if (s.sha(PLAN)!=PIN or s.sha(t.PLAN)!=t.PIN or s.sha(core)!=p["core"] or s.sha(t.__file__)!=p["worker"]
        or any(s.sha(f)!=h for f,h in json.loads(t.PLAN.read_bytes())["pins"].items())):
        raise ValueError("Changed first pass")
    starts = json.loads(gzip.decompress(core.read_bytes()))["checkpoints"]
    if create:
        import tidy3d as td
        if td.__version__!="2.11.2" or os.getenv("CUDA_VISIBLE_DEVICES")!="":
            raise ValueError("Local CPU only")
        home.mkdir(exist_ok=True)
    marks, scores, groups = [], [], {810:{},830:{}}
    for nm,source,n,ks in s.inputs():
        for r in (80,100):
            stem = f"{nm}-{source}-{r}-"
            spec = [t.PIN,p["worker"],"core",r,nm,source,n,0.,n,"2.11.2"]
            seed, z, original = samples(raw,stem+"0",spec,starts[len(marks)])
            target = float(z.real.mean())
            for i,k in enumerate(ks):
                spec = [PIN,s.sha(__file__),seed,"2.11.2",r,nm,n,k,target]
                key,indices,fields = samples(home,stem+str(i),spec,create=create)
                marks.append(key)
                if i==0:
                    ids, v, gap = t.review.match(fields,original)
                    scores.append([bool(ids[0]!=ids[1]),float(v.min()),float(gap.min())])
                groups[nm][source,r,i] = (indices,fields)
    seed_match = all(unique and v>=.95 and gap>=.20 for unique,v,gap in scores)
    # Only this scoring stage reads the native solutions.
    native = t.baseline.read_cases(ref)
    base = t.baseline.score(ref)
    expected = json.loads(gzip.decompress(PLAN.with_name("strip-si30.json.gz").read_bytes()))
    if dict(expected,review=base["review"])!=base:
        raise ValueError("Different native scores")
    results = {nm:t.review.study(nm,data,base["results"],native) for nm,data in groups.items()}
    passed = seed_match and all(v["eligible"] and v["qualified_split"] for v in results.values())
    return dict(plan=PIN, worker=s.sha(__file__), checkpoints=marks, seed_match=scores,
                passed=passed, results=results)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("core","home","ref","output"):
        ap.add_argument(name,type=Path)
    ap.add_argument("--acquire",action="store_true")
    args=ap.parse_args()
    report=run(args.core,args.home,args.ref,args.acquire)
    s.save(args.output,report)
    print(report["passed"])
