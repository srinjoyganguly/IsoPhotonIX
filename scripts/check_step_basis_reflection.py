"""Measure junction r and t over already acquired transverse mode bases, in a fixed physical gauge."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from backend.vector_eme import vector_network
from compare_vector_step_meep import measured_bases, pair


def measure(root):
    rows=[]
    for mesh in (24,32):
        complete=measured_bases(root,mesh)
        for count in (4,8,16,24,32,48,64):
            bases=[m[:count] for m in complete]
            def cut_shell(row):
                if count==len(row):return None
                b0,b1=row[count-1]["beta"],row[count]["beta"]
                return bool(abs(b0-b1)<1e-6*max(1.,abs(b0),abs(b1)))
            splits=[cut_shell(m) for m in complete]
            for projection in ("reciprocal","reciprocal-reverse"):
                data=vector_network(bases,[0.,0.],projection=projection)
                for column in (0,1,count,count+1):
                    mode=column%count;side=int(column>=count);other=column+count*(1-2*side)
                    rows.append(dict(mesh=mesh,basis_count=count,splits_shell=splits,projection=projection,
                        pol=("TE","TM")[mode],incident=("500 nm","460 nm")[side],r=pair(data["S"][column,column]),
                        t=pair(data["S"][other,column]),field_residual=float(data["interface_residuals"][0,column])))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("basis",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    a.output.write_text(json.dumps(measure(a.basis),separators=(",",":"),allow_nan=False)+"\n")
