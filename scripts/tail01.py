"""Compare finite geometric tails against independently integrated native samples."""
import cmath
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts.turn01 import arc, axis, check, digest, load, ri

PLAN = "8439c072d332678dd45bb58d4158323b904f8c0057bc181bac80243a30f9d046"
PRIOR = "4238c858212ed3798064c01312253b2e69bd84df2ffaddf306d906728596bc8c"


def train(a,b,n):
    q = b/a
    direct = sum(a*q**k for k in range(n))
    closed = a*(1-q**n)/(1-q) if q != 1 else n*a
    check(abs(direct-closed)<=1e-11, "geometric series")
    return direct


def partition(t, field, w, inc, full, shift):
    edges = 81.5+shift+89*np.arange(36)
    idx = np.searchsorted(t,edges)
    check(0<idx[0] and idx[-1]<len(t) and (np.diff(idx)>0).all(), "block boundaries")
    k = np.searchsorted(arc.BASIS,w)
    x = (w-arc.BASIS[k-1])/(arc.BASIS[k]-arc.BASIS[k-1])
    raw = (1-x)*field[:,k-1]+x*field[:,k]
    samples = raw * np.exp(2j*np.pi*t/w) * ((t[1]-t[0])/inc)
    blocks = np.add.reduceat(samples,np.r_[0,idx])
    direct = (t[1]-t[0])/inc*sum(v*cmath.exp(2j*cmath.pi*s/w) for s,v in zip(t,raw,strict=True))
    check(abs(sum(blocks)-full)<=1e-10 and abs(sum(blocks)-direct)<=1e-10, "incomplete train")
    return ri(blocks)


def assess(guess, full, valid):
    phase = abs(cmath.phase(guess/full))
    power = abs(guess)**2-abs(full)**2
    return [valid, abs(power)<=.02, min(abs(guess),abs(full))>=.02 and phase<=.10]


def score(row, splits):
    tests = {key: [] for key in ("taper","1","5","7")}
    for j,(ok,z) in enumerate(zip(row["eligible"],row["full"],strict=True)):
        full = complex(*z)
        for packet in row["packets"]:
            abc, bits = packet[j]
            a, b, _ = [complex(*v) for v in abc]
            guess = train(a,b,35)
            tests["taper"].append([ok,*assess(guess,full,bits==7 and 0<abs(b/a)<1)])
        for shifted in splits:
            prompt,*blocks,remainder = [complex(*z) for z in shifted[j]]
            for m in (1,5,7):
                groups = [sum(blocks[i:i+m]) for i in range(0,35,m)]
                a,b = groups[:2]
                check(min(abs(a),abs(b))>1e-10, "weak group")
                guess = prompt+train(a,b,len(groups))
                error = max(abs(groups[k]-a*(b/a)**k) for k in range(2,len(groups)))
                valid = 0<abs(b/a)<1 and error<=.005 and abs(remainder)<=.005
                tests[str(m)].append([ok,*assess(guess,full,valid)])
    return tests


def main(data, path):
    source = axis.EV/"turn01.json.gz"
    check(digest(source)==PRIOR and digest(axis.EV/"tail01.md")==PLAN, "protocol")
    results, rows = {}, {}
    for key, row in json.loads(gzip.decompress(source.read_bytes()))["raw"].items():
        t, channels, waves, inc, full, flags = load(data,*map(int,key.split("-")))
        np.testing.assert_allclose(ri(full),row["full"],rtol=0,atol=1e-11)
        check(flags==row["eligible"],"eligibility")
        splits = [[partition(t,channels[0][1],w,b,z,s) for w,b,z in zip(waves,inc,full,strict=True)]
                  for s in (-1,0,1)]
        results[key] = splits
        for m,checks in score(row,splits).items():
            rows.setdefault(m,[]).extend(checks)
    totals = {}
    for m,tests in rows.items():
        v = np.array(tests,bool)
        eligible = v[v[:,0]]
        totals[m] = [len(v),len(eligible),*eligible[:,1:].sum(0).tolist(),int(eligible.all(1).sum())]
    print(totals)
    record = dict(plan=PLAN,prior=PRIOR,code=digest(__file__),blocks=results,scores=totals)
    with path.open("xb") as f:
        f.write(gzip.compress(json.dumps(record,allow_nan=False,separators=(",",":")).encode(),mtime=0))


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
