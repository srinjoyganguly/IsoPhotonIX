"""Freeze an unequal-length forecast, then build the corresponding direct sample."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scripts import review_half_circuit01 as d

h,b,c = d.h,d.b,d.c
PLAN = h.PLAN.with_name("circuit01-mix.txt")
PIN = "f449b2d7ba0b79851452a4e9565e9b16c88c2316c12a081dc21e90a777853bed"
OUT = PLAN.with_suffix(".json.gz")
CASE = "13"


def asymmetric(a,z):
    """Left B (3 µm), right A (1 µm). Same throughput, distinct reflection."""
    p = np.array([[1.,-1.],[1.,1.]])
    ta,ra = (v@p for v in a)
    tb,rb = (v@p for v in z)
    denom = 1-ra*rb
    if np.min(abs(denom))<1e-10:
        raise ValueError("Pole")
    t = (ta*tb/denom)@p.T/2
    left = (rb+tb*tb*ra/denom)@p.T/2
    right = (ra+ta*ta*rb/denom)@p.T/2
    x = d.complete(t,left)
    x[:,2:,2:] = d.complete(t,right)[:,2:,2:]
    return x


def forecast(m):
    from importlib.metadata import version
    import skrf
    if c.sha(PLAN)!=PIN or version("scikit-rf")!="1.8.0":
        raise ValueError("Protocol or reader")
    def component(case):
        v,row = d.measured(m,case)
        _,u,t = np.split(v,3,axis=1)
        block = d.model(m,case,1/np.asarray(c.model()["frequency_per_um"]),b.rates(m)[2],
                        d.complete(t,u),row["data"])
        stream,side = d.export_touchstone(block)
        restored = d.import_touchstone(stream,json.loads(json.dumps(side)))
        if restored!=block:
            raise ValueError("Changed optical mapping")
        with h.TemporaryDirectory(dir=h.ROOT) as tmp:
            p = Path(tmp)/"component.s4p"
            p.write_bytes(stream)
            rf = skrf.Network(str(p))
        return (t,u),restored,rf
    a,right,rf_a = component("1")
    z,left,rf_b = component("3")
    def solve(cross):
        x = d.network(left,cross=cross)
        x["models"]["second"] = right
        x["instances"][1]["model"] = "second"
        return d.readout(x)
    expected = asymmetric(a,z)
    external = skrf.cascade(rf_b,rf_a)
    y = solve(False)
    errors = [float(np.max(abs(expected-x))) for x in (y,external.s)]
    if not np.isfinite(errors).all() or max(errors)>1e-11:
        raise ValueError(errors)
    return dict(plan=PIN,worker=c.sha(Path(__file__)),m=m,library=c.sha(Path(d.__file__)),
        inputs=[d.fingerprint(x) for x in (right,left)],errors=errors,
        s=b.c.native.as_pairs(y[:,:,3]),cross=b.c.native.as_pairs(solve(True)[:,:,3]),
        singular=float(np.max(np.linalg.svd(y,compute_uv=False))),
        reciprocity=float(np.max(abs(y-y.transpose(0,2,1)))))


def registered(m,write=False):
    p = h.ROOT/f"forecast{m}.json"
    seal = p.with_suffix(".sha256")
    if write and not p.exists():
        with p.open("x") as g:
            json.dump(forecast(m),g,allow_nan=False)
        with seal.open("x") as g:
            g.write(c.sha(p))
    data = c.read(p)
    if (m not in (16,20,24) or c.sha(PLAN)!=PIN or c.sha(p)!=seal.read_text() or data["m"]!=m
            or data["plan"]!=PIN or data["worker"]!=c.sha(Path(__file__))
            or data["library"]!=c.sha(Path(d.__file__))):
        raise ValueError("Unregistered forecast")
    return data,c.sha(p)


def tensor(m,case,source,meta,out):
    import h5py
    if case!=CASE:
        raise ValueError("Wrong device")
    with h.gzip.open(source) as f,out.open("xb") as g:
        h.shutil.copyfileobj(f,g)
    if c.sha(out)!=meta["file"]:
        raise ValueError("Original structure")
    shape = (22*m-1,11*m//2-1,5*m//4+1)
    with h5py.File(out,"r+") as file:
        v = file["chi1inv"][:]
        if sha256(v).hexdigest()!=meta["active"]:
            raise ValueError("Original tensor")
        right,left = v.copy(),v.copy()
        checks = []
        for (j,k),sl in c.parent.w.blocks(file["num_chi1inv"][:],len(v)):
            if sl.stop-sl.start!=np.prod(shape) or (j,k) not in ((0,0),(1,1),(4,2)):
                continue
            j,k = int(j),int(k)
            a = v[sl].reshape(shape)
            axes = [(2*np.arange(n)+start+int(i==k))/(2*m)
                    for i,(n,start) in enumerate(zip(shape,(-22*m+2,-11*m//2+2,-2)))]
            x = axes[0]
            r,l = right[sl].reshape(shape),left[sl].reshape(shape)
            r[:] = h.timer.splice.slide(a,x,m,1)
            l[:] = h.timer.splice.slide(a,x,m,3)
            a[x>=0],a[x<0] = r[x>=0],l[x<0]
            i = np.unravel_index(np.argmax(abs(a-l)),shape)
            if abs(a[i]-l[i])<.1 or np.max(abs(a-r))<.1:
                raise ValueError("Missing intervention")
            checks.append([j,k,[float(s[t]) for t,s in zip(i,axes)],float(a[i])])
        for k,x in ((1,right),(3,left)):
            p = b.ROOT/f"exact/{m}-{k}/stage.json"
            if (c.sha(p)!=b.r.packet("circuit01")["rows"][f"{m}-{k}"]["stage"][0]
                    or sha256(x).hexdigest()!=c.read(p)["key"]["active"]):
                raise ValueError("Changed parent")
        if len(checks)!=3 or not np.isfinite(v).all():
            raise ValueError("Changed imports")
        file["chi1inv"][:] = v
        return checks,meta["active"],sha256(v).hexdigest()


@contextmanager
def mix(m):
    """Extend the frozen single-worker reader with the separate mixed mask."""
    _,digest = registered(m)
    original,old,cases = h.build,h.tensor,h.CASES
    def build(mp,mesh,case):
        if mesh!=m or case!=CASE:
            raise ValueError("Unexpected run")
        result = original(mp,m,case)
        result[-1].update(mixed=PIN,driver=c.sha(Path(__file__)),forecast=digest)
        return result
    try:
        h.build,h.tensor,h.CASES = build,tensor,(*cases,CASE)
        yield
    finally:
        h.build,h.tensor,h.CASES = original,old,cases


def verify(m):
    pre,digest = registered(m)
    if forecast(m)!=pre:
        raise ValueError("Forecast changed")
    p = c.read(h.ROOT/f"{m}-{CASE}/review.json")["key"]
    if p["mixed"]!=PIN or p["driver"]!=c.sha(Path(__file__)) or p["forecast"]!=digest:
        raise ValueError("Acquisition")
    actual,row = d.measured(m,CASE)
    target = actual[:,:4]
    pred,swapped = (np.asarray(pre[k])@[1,1j] for k in ("s","cross"))
    primary = d.tests(pred,target)
    ref = b.r.packet("circuit01")["rows"]
    mean = sum(b.r.column(ref[f"{m}-{i}"]["s"]) for i in (1,3))/2
    controls = [d.tests(v,target) for v in (b.rates(m)[0],mean,swapped)]
    far = np.array(c.read(h.ROOT/f"{m}-{CASE}/review.json")["mutual"])@[1,1j]
    mutual = d.r.compare(far[:,:2],target[:,:2])
    inputs = {k:d.trial(m,k)["passed"] for k in ("S","1","3")}
    ok = (pre["singular"]<=1.000001 and pre["reciprocity"]<=1e-6 and mutual[0]=="pppppp"
          and not primary[2][2] and all(v[0]=="pppppp" for v in primary[:2])
          and all("f" in v[0][0] for v in controls))
    return dict(row,forecast=pre,seal=digest,primary=primary,controls=controls,inputs=inputs,
        predicted_minus_measured=c.native.as_pairs(pred-target),mutual_far=mutual,
        passed=bool(ok and all(inputs.values())))


if __name__=="__main__":
    mode,*args = sys.argv[1:]
    if mode in ("write","check"):
        meshes = tuple(map(int,args)) or (16,20,24)
        if meshes not in ((16,20),(16,20,24)):
            raise ValueError("Mesh set")
        x = {str(m):verify(m) for m in meshes}
        data = b.r.b.encoded(x)
        if mode=="write":
            with OUT.open("xb") as g:
                g.write(data)
        if OUT.read_bytes()!=data:
            raise ValueError("Review")
        print(c.sha(OUT),[v["passed"] for v in x.values()])
    elif mode=="forecast":
        m = int(args[0])
        x,key = registered(m,True)
        if x!=forecast(m):
            raise ValueError("Prediction")
        print(key,x["errors"])
    elif mode in ("acquire","replay"):
        m = int(args[0])
        with mix(m):
            h.run(m,CASE,"check" if mode=="replay" else mode)
    else:
        raise ValueError("Expected forecast M, acquire M, replay M, write, check")
