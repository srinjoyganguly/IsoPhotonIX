"""Search three-layer sequences from an explicitly synthetic index library."""
import argparse
from hashlib import sha256
from itertools import product,permutations
import json
from pathlib import Path

import numpy as np

from scripts import bound_coating_si30 as b

m = b.m
PLAN = m.PLAN.with_name("order-si30-protocol.json")
STEP = m.SLACK/16


def stresses():
    # Maps unit directions into the two 2.5-sigma ellipsoids in µm.
    # For the common law only the all-ones eigenvector has extra variance.
    axes = np.eye(3)
    u = np.vstack([axes,-axes,np.array(list(product((-1,1),repeat=3)))/np.sqrt(3)])
    a = .002*axes+(np.sqrt(.002**2+3*.003**2)-.002)/3
    return 2.5*np.vstack([np.zeros(3),u*m.NOISE,u@a])


def score(n,d,w,noise):
    x = np.asarray(d)[:,None]+noise
    a,b,c = (m.matrix(n,x,w,t,p)[0] for t,p in [(0,0),(45,0),(45,1)])
    normal = a[:,0].mean(1)/.002
    oblique = (b[:,0]+c[:,0]).mean(1)/.02
    worst = np.maximum.reduce([v.max((1,2)) for v in (a,b,c)])/.02
    return np.maximum(np.maximum(normal,oblique),worst)


def refine(n,d,w,noise):
    moves = np.array(sorted({q for v in [(1,0,0),(-1,0,0),(1,-1,0)] for q in permutations(v)}))
    step = STEP
    value = score(n,[d],w,noise)[0]
    for k in range(240):
        trials = d+step*moves
        ok = (trials>=m.LOW-1e-14).all(1)&(trials.sum(1)<=m.TOTAL+1e-14)
        trials = trials[ok]
        values = score(n,trials,w,noise)
        i = np.argmin(values)
        if values[i]<value-1e-13:
            d,value = trials[i],values[i]
        elif step<=m.SLACK/65536:
            return d,value,k+1
        else:
            step /= 2
    return d,value,240


def freeze(path):
    n,w,_ = m.inputs()
    prior = b.s.read()
    p = json.loads(PLAN.read_bytes())
    if (m.sha(PLAN)!="70b273e0b4c38eaa9dc89017fcd615d05ad92f10521415b926fdd9b1527aa1de"
            or m.sha(b.__file__)!=p["parent"]):
        raise ValueError("Invalid order search")
    noise = stresses()
    grid = m.LOW+STEP*np.array([t for t in product(range(17),repeat=3) if sum(t)<=16])
    rows = []
    for order in product(p["library"],repeat=3):
        if order[0]==order[1] or order[1]==order[2]:
            continue
        seq = np.array([n[0],*order,n[-1]])
        y = score(seq,grid,w,noise[:1])
        j = np.argmin(y)
        loss = score(seq,[grid[j]],w,noise)[0]
        rows.append((seq,grid[j],y[j],loss))
        if len(rows)%512==0:
            print("completed",len(rows),flush=True)
    table = np.array([[*a,*x,r,t] for a,x,r,t in rows],dtype="<f8")
    if path:
        with path.open("xb") as out:
            np.save(out,table,allow_pickle=False)
    ranked = sorted(rows,key=lambda v:v[3])
    best = []
    for a,x,_,_ in ranked[:24]:
        d,value,count = refine(a,x,w,noise)
        best.append((a,d,value,count))
    selected = min(best,key=lambda v:v[2])
    controls = [selected,min(rows,key=lambda v:v[2]),ranked[0],
                (n,np.array(prior["d"][prior["chosen"]]))]
    designs = []
    for seq,x,*_ in controls:
        loss = [float(score(seq,[x],w,z)[0]) for z in (noise[:1],noise)]
        designs.append(dict(index=seq.tolist(),d=x.tolist(),scores=loss))
    return dict(plan=m.sha(PLAN),script=m.sha(__file__),base=m.sha(m.__file__),
                numpy=np.__version__,table_sha256=sha256(table.tobytes()).hexdigest(),
                topology_count=len(rows),grid_count=len(grid),
                order="winner, best nominal grid, best stressed grid, prior. Scores nominal and stressed.",
                designs=designs,finalists=[[float(y),k] for a,d,y,k in best])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--table",type=Path)
    args = parser.parse_args()
    m.save(args.output,freeze(args.table))
