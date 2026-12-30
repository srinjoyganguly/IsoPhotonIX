"""Independently replay one grid winner for each synthetic order."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts import score_order_si30 as s


def audit(path):
    table = np.load(path,allow_pickle=False)
    design = s.read()
    meta = json.loads(gzip.decompress(s.o.PLAN.with_name("order-si30-design.json.gz").read_bytes()))
    if sha256(table.tobytes()).hexdigest()!=meta["table_sha256"]:
        raise ValueError("Grid changed")
    lib = json.loads(s.o.PLAN.read_bytes())["library"]
    orders = [t for t in s.o.product(lib,repeat=3) if t[0]!=t[1] and t[1]!=t[2]]
    np.testing.assert_array_equal(table[:,1:4],orders)
    _,w,_ = s.m.inputs()
    scores = []
    for row in table:
        a,b,c = [s.m.objective(row[:5],row[5:8],w,t,p)[0] for t,p in ((0,0),(45,0),(45,1))]
        scores.append(max(a.mean()/.002,(b+c).mean()/.02,np.max([a,b,c])/.02))
    np.testing.assert_allclose(scores,table[:,8],atol=1e-11,rtol=0)
    for key,column in ((1,8),(2,9)):
        row = table[table[:,column].argmin()]
        np.testing.assert_array_equal(row[:8],design[key]["index"]+design[key]["d"])
    up = np.all(np.diff(table[:,1:4],axis=1)>0,axis=1)
    return dict(script=s.m.sha(__file__),design=s.PIN,error=max(abs(scores-table[:,8])),
                ascending=int(sum(up)),total=len(up),nominal=int(sum(table[:,8]<=1)),
                nominal_ascending=int(sum(up&(table[:,8]<=1))),stressed=int(sum(table[:,9]<=1)))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    s.m.save(a.output,audit(a.table))
