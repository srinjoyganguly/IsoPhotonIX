"""Review extra-even prediction while retaining all unavailable inputs."""
import gzip
import json
import sys
from pathlib import Path
import numpy as np
from scripts.bend30_bands import encoded
from scripts import beat_bend01 as b, mask_bend01 as mask, periodic_bend01 as periodic

r,c=b.review,b.c


def trial(m):
    p=b.ROOT/f"prediction{m}.json"
    plan=c.read(p)
    if c.sha(p)!=p.with_suffix(".sha256").read_text() or c.sha(b.PLAN)!=b.PIN:
        raise ValueError("Forecast")
    early,patch1=b.observed(m,1)
    actual,patch3=b.observed(m,3)
    parity=r.parity(actual)[:,0]
    entries={}
    for name in ("main","fixed","original"):
        score=[]
        for i,x in enumerate(plan[name]):
            if any(z is None for v in x for z in v):
                score.append(None)
                continue
            col=np.asarray(x)[None]@[1,1j]
            pair=r.parity(col)[:,0,0]
            angle=np.angle(pair/parity[:,i])
            strong=bool(np.min(abs(np.stack([pair,parity[:,i]]))**2)>.02)
            gate=r.compare(col,actual[i:i+1,:2])
            ok=strong and abs(angle[0])<=.12 and gate[0]=="pp"
            score.append([gate,angle.tolist(),strong,bool(ok),bool(ok and plan["valid"][i])])
        entries[name]=score
    def first(patch,sign=1):
        u=patch[::2]+sign*patch[1::2]
        if np.min(abs(u/patch[0]))<=.02:
            raise ValueError("Dark patch")
        return u[5]/u[0]
    e1,e3=(r.parity(v)[0,0] for v in (early,actual))
    col,beta,lead=b.b.rates(m)
    base=r.parity(col)[0,0]
    pred=lambda s:base*np.exp(2j*s*(beta[:,0]-lead))
    root=np.sqrt(e1/pred(-1))-1
    out=np.sqrt(e3/pred(1))-1
    expected=np.exp(2j*(beta[:,0]-lead))*(out+1)/(root+1)
    ratio=first(patch3)/first(patch1)
    half=np.angle(ratio/expected)
    eligible=bool(np.all(abs(np.angle(e3/pred(1)))<=np.pi/2))
    for L in (1,3):
        with gzip.open(b.b.ROOT/f"exact/{m}-{L}/review.json.gz") as f:
            tests=json.load(f)["row"]["local"]
        eligible=eligible and not tests["eh"][2] and not tests["endpoint"][2]
    return dict(half_inputs=eligible,plan=b.PIN,script=c.sha(Path(__file__)),forecast=c.sha(p),m=m,rows=entries,valid=plan["valid"],
        observed_rotation=np.angle(-out/root).tolist(),residual_ratio=abs(out/root).tolist(),
        half=half.tolist(),half_summary=r.old.summary(half))


OUT=b.b.PLAN.with_name("circuit01-beat.json.gz")


def prepare():
    # Forecasting worker was frozen with a local registration before obtaining
    # any of the held-out m20/24/28 transmissions. Preserve its literal SHA.
    src=b.b.PLAN.with_name("circuit01-beat.txt")
    if c.sha(src)!=b.PIN:
        raise ValueError("Beat registration")
    b.PLAN.parent.mkdir(exist_ok=True,parents=True)
    if not b.PLAN.exists():
        with b.PLAN.open("xb") as f:
            f.write(src.read_bytes())
    b.verify()


def analysis(meshes):
    prepare()
    bands,score,geometry={},{},{}
    for m in meshes:
        raw=b.rates(m)
        b.predict(m)
        model=c.read(b.ROOT/f"prediction{m}.json")
        q=b.ROOT/f"periodic{m}.npz"
        measured=c.read(q.with_suffix(".check.json"))
        if (measured["data"]!=c.sha(q) or measured["plan"]!=periodic.PIN
                or measured["worker"]!=c.sha(Path(periodic.__file__))):
            raise ValueError(q)
        def channels(rows):
            plus,minus=[[v[0] for v in rows if v[1]==p] for p in (1,-1)]
            return [plus[0] if plus else None,minus[0] if minus else None,plus[1] if len(plus)>1 else None]
        bands[m]=dict(actual=[[channels(v) for v in group] for group in raw["bands"]],
            differences=model["err"],box=model["box"],delta=model["delta"],tensor=measured["tensor"],
            periodic=[[channels(v["modes"]),v["error"]] for v in measured.get("rows",[])],
            checked=measured.get("in_range",False),data=c.sha(q),rates=c.sha(b.ROOT/f"modes{m}.json"))
        score[m]=trial(m)
        for L in (1,3):
            v=mask.mask(m,L)
            geometry[f"{m}-{L}"]=v["rows"]
    return dict(worker=c.sha(Path(b.__file__)),plan=b.PIN,mask=mask.PIN,periodic=periodic.PIN,
        order="Frequency order as bend01. Index rows even, odd, extra even. Actual masks in 7x4 and 8x5 boxes. "
              "Rate errors and box changes unwrapped over 19 um, rad. Tensor per component: mismatches, "
              "maximum diagonal difference, maximum off-diagonal. Trial scores include original complex gates, "
              "two parity errors rad, strong parity, numerical pass, pass with rate checks. "
              "m16 exploratory. Fixed uses -pi rad/um. Half diagnostics use measured output phases.",
        geometry=geometry,bands=bands,scores=score)


if __name__=="__main__":
    prepare()
    if sys.argv[1:]==["prepare"]:
        print(b.PIN)
    elif len(sys.argv)==3 and sys.argv[1]=="forecast":
        b.predict(int(sys.argv[2]))
    elif sys.argv[1:] in (["write"],["check"]):
        data=encoded(analysis(b.b.MESHES))
        if sys.argv[1]=="write":
            with OUT.open("xb") as f:
                f.write(data)
        if OUT.read_bytes()!=data:
            raise ValueError("Different beat report")
        print(c.sha(OUT))
    else:
        raise ValueError("Use prepare, forecast MESH, write or check")
