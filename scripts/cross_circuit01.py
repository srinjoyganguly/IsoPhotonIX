"""Y-reflected cross transmission with a centre-Ey gauge."""
from pathlib import Path
import sys
import numpy as np
from scripts import lorentz_circuit01 as l

d,b,c = l.d,l.b,l.c
PLAN = l.PLAN.with_name("circuit01-yflip.txt")
PIN = "f8b1a4b79baffa348ae48600e9c55b2379b9b2f3f239887cc80a64cec3bc18e5"
OUT = PLAN.with_suffix(".json.gz")


def mirror(a,m):
    start = 0
    chunks = []
    for j,g in enumerate(l.chunks(m)):
        stop = start+np.prod(g)
        q = a[:,start:stop].reshape(2,*g,3)
        # Ez,Hy followed by Ey,Hz. Reflect in y and restore the Ey gauge.
        chunks.append((-1 if j<3 else 1)*q[:,:,::-1].reshape(2,-1,3))
        start = stop
    if a.shape!=(2,start,3):
        raise ValueError("Grid")
    return np.concatenate(chunks,axis=1)


def forecast(m):
    if c.sha(PLAN)!=PIN:
        raise ValueError("Protocol")
    base = l.sealed(m)
    inc,cols,_ = l.inputs(m)
    ix = l.permutation(m)
    errors = []
    if m in (16,20):
        ref = b.sources(m)[1]
        low = ref.with_name("right_lower-reference.npz")
        key = c.read(ref.with_suffix(".json"))["checkpoint_key"].replace("/right_upper","/right_lower")
        row = c.native.read_checkpoint(low.with_suffix(".json"),low,key)
        if not c.parent.settled(row["reference"],m):
            raise ValueError("Lower incident")
        with np.load(low) as a,np.load(ref) as z:
            lower = l.field(a,"")/a["incident"]
            for v in (mirror(inc,m),inc):
                errors.append((np.linalg.norm(v/z["incident"]-lower,axis=1)/np.linalg.norm(lower,axis=1)).tolist())
    def cross(x,y,flip):
        def product(a,t):
            if flip:
                rev = mirror(t,m)
                np.testing.assert_array_equal(mirror(rev,m),t)
                np.testing.assert_array_equal(mirror(t[:,ix],m),rev[:,ix])
                flux = d.r.mutual.flux
                np.testing.assert_allclose(flux(t),flux(rev),atol=1e-11,rtol=0)
                t = rev
            return l.reflected(a,t[:,ix])
        value = sum(product(*v) for v in zip(cols[x],cols[y][::-1],strict=True))
        return c.native.as_pairs(value/l.reflected(inc,inc[:,ix]))
    return dict(plan=PIN,worker=c.sha(Path(__file__)),fields=base["seal"],errors=errors,
                straight=cross("S","S",True),wrong=cross("1","3",False),mixed=cross("1","3",True))


def seal(m,write=False):
    p = d.h.ROOT/f"cross{m}.json"
    a = forecast(m)
    if write and not p.exists():
        c.native.atomic_json(p,a)
        with p.with_suffix(".sha256").open("x") as f:
            f.write(c.sha(p))
    if c.sha(p)!=p.with_suffix(".sha256").read_text() or a!=c.read(p):
        raise ValueError("Changed forecast")
    return dict(a,seal=c.sha(p))


def review(m):
    a = seal(m)
    y = l.sealed(m)["mirror"]
    lorentz = b.r.packet("circuit01-lorentz")["rows"][str(m)]
    if lorentz["forecast"]["seal"]!=a["fields"]:
        raise ValueError("Field audit")
    raw,_ = d.measured(m,"13")
    pred = np.asarray(c.read(d.h.ROOT/f"forecast{m}.json")["s"])@[1,1j]
    direct = raw[:,:4]
    def col(x):
        return np.asarray(x)@[1,1j]
    pred[:,0],pred[:,1] = col(a["mixed"]),col(y["mixed"])
    wrong = d.r.compare(col(a["wrong"])[:,None],direct[:,:1])
    scores = d.tests(pred,direct)
    line = d.r.compare(col(a["straight"])[:,None],np.zeros_like(direct[:,:1]))
    ok = (lorentz["mirror"]["passed"] and line[0]=="ppp" and scores[0][0]=="pppppp"
            and not scores[2][2] and (not a["errors"] or np.max(a["errors"][0])<=.06))
    return dict(a,passed=bool(ok),control=line,scores=scores,unreflected=wrong,
                residual=c.native.as_pairs(pred-direct))


if __name__=="__main__":
    mode,*args = sys.argv[1:]
    if mode=="forecast":
        a = seal(int(args[0]),True)
        print(a["seal"],a["errors"])
    elif mode in ("write","check"):
        rows = {m:review(m) for m in (16,20,24)}
        data = b.r.b.encoded(rows)
        if mode=="write":
            with OUT.open("xb") as f:
                f.write(data)
        if data!=OUT.read_bytes():
            raise ValueError("Cross review")
        print(c.sha(OUT),[v["passed"] for v in rows.values()])
    else:
        raise ValueError("Expected forecast M, write, check")
