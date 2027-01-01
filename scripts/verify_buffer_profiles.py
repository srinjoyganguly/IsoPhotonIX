"""Independent exact-grid audit of all 36 wider-guide comparisons. No solver needed."""
from fractions import Fraction as F
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def check(ok):
    if not ok:
        raise ValueError("Invalid or inconsistent signed profile evidence")


def metrics(a,b):
    """Apply the inclusive 5% gates before division or conversion to binary64."""
    check(len(a)==len(b)>0)
    x,y=([F(t) for t in v] for v in (a,b))
    den=sum(t*t for t in y)
    check(den>0)
    d=sum((i-j)**2 for i,j in zip(x,y))
    change=abs(sum(t*t for t in x)-den)
    return math.sqrt(float(d/den)),float(change/den),400*d<=den and 20*change<=den


def trace(field,r):
    def value(x,y):
        def blend(n,t,f):
            q=F(n-1,2)+r*t
            i=math.floor(q)
            check(0<=i<n-1)
            return (i+1-q)*f(i)+(q-i)*f(i+1)
        def column(i):
            def plane(j):
                k=field.shape[2]//2
                return (F(float(field[i,j,k-1]))+F(float(field[i,j,k])))/2
            return blend(field.shape[1],y,plane)
        return blend(field.shape[0],x,column)
    line={"axis":[value(F(i,40),0) for i in range(101)]}
    for x in (1.,1.5,2.):
        line[str(x)]=[value(F(x),F(i,50)) for i in range(-50,51)]
    return line


def profiles(case,r,wide):
    root=Path("datasets/dense-guides")
    record=case["cpu"]
    folder=(root/"buffer" if wide else root)/(record["identity"]["case"]["name"]+"-cpu")
    p=folder/"Ey.npy"
    field=np.load(p,mmap_mode="r",allow_pickle=False)
    check(field.dtype==np.float64 and field.shape==(8*r,9*r//2 if wide else 4*r,4*r))
    # Original-width identities cover the array. Wider ones include the NPY header.
    check(field.flags.c_contiguous and field.offset+field.nbytes==p.stat().st_size)
    if wide:
        with p.open("rb") as f:
            identity=hashlib.file_digest(f,"sha256")
    else:
        identity=hashlib.sha256(field)
    check(identity.hexdigest()==record["arrays"]["Ey"][0])
    return trace(field,r)


def verify():
    def read(name,digest):
        raw=Path("docs/verification",name+".json.gz").read_bytes()
        check(hashlib.sha256(raw).hexdigest()==digest)
        return json.loads(gzip.decompress(raw))

    previous=read("meep-buffer","bb9e1cb01c80b88bcad971655e06b21ab4280ecc59bd36ddcc8faa8d1273bf8e")
    wide=read("buffer01","1682a4cedf328589038fe3b97baaacee559e9f83d1e9387a2f3288d32ec85e4a")["cases"]
    narrow=read("meep-fine","0a5bba65621a289173202c880895d92eebd519de42db59358ccb9995de400416")["cases"]
    narrow["52"]=read("meep-52","e49ae2547590fbf946eee8cbcd2ed6afde927943d8ea72ca84073d8379b58d47")
    old={"40":profiles(previous["cases"]["40"],40,True)}
    errors=[]
    for key in ("44","48","52"):
        row=wide[key]
        y=profiles(row,int(key),True)
        for tag,x in dict(old,width=profiles(narrow[key],int(key),False)).items():
            for k in y:
                a,b,passed=metrics(x[k],y[k])
                ref=row["tests"][tag][k]
                check(passed and ref["passed"] is True)
                errors.append(max(abs(a-ref["trace"]),abs(b-ref["mean_square"])))
        old[key]=y
    check(len(errors)==36 and max(errors)<1e-12)
    print(len(errors),"line pairs confirmed. Largest score difference",max(errors))


if __name__=="__main__":
    verify()
