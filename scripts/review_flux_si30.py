"""Compare signed end-window power and storage with independently fitted poles."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts import poles_si30 as p, flux_si30 as m
from scripts import offset_si30 as o


def read(root,r,bus):
    path = root/f"r{r}-{'loaded' if bus else 'isolated'}"
    receipt = path/"run.json"
    rec = json.loads(receipt.read_bytes())
    samples = path/"samples.npy"
    pilot = root/"pilot"
    meta = json.loads((pilot/"verified.json").read_bytes())
    if (rec["worker"]!=m.sha(m.__file__) or rec["protocol"]!=m.sha(m.PLAN)
            or rec["library"]!=m.LIBRARY or rec["version"]!="1.35.0"
            or rec["r"]!=r or rec["bus"] is not bus or len(rec["cpu"])!=1
            or rec["steps"]!=2*r*320.25 or rec["samples"]!=m.sha(samples)
            or rec["pilot"]!=m.sha(pilot/"verified.json")
            or any(meta[k]!=rec[k] for k in ("worker","protocol","library","version"))
            or meta["control"]!=m.sha(pilot/"control.npz")):
        raise ValueError("Mismatched acquisition")
    with np.load(pilot/"control.npz",allow_pickle=False) as q:
        np.testing.assert_array_equal(q["unbroken"],q["resumed"])
    a = np.load(samples,allow_pickle=False)
    if (a.shape!=(1283,13) or a.dtype!=np.float64 or not np.isfinite(a).all()
            or not np.array_equal(a[:,0],np.arange(1283)/8) or not np.all(a[:,4]>0)):
        raise ValueError("Invalid monitor data")
    return a,m.sha(receipt)


def integrate(data,start):
    v = data[(data[:,0]>=start)&(data[:,0]<=start+100)]
    t,u = v[:,0],v[:,4]
    loss = u[0]-u[-1]
    if loss==0:
        raise ArithmeticError("Zero storage change")
    centred = t-t.mean()
    slope = -(centred@np.log(u))/(centred@centred)
    def integral(stride):
        return np.trapezoid(v[::stride,4:],t[::stride],axis=0)
    z = integral(1)
    energy,faces,ends = z[0],z[1:7],z[7:]
    total = faces.sum()
    gross = ends.sum()
    diff = z-integral(2)
    decimation = max(abs(diff[1:]).max(),abs(diff[1:7].sum()),abs(diff[7:].sum()))
    symmetry = max(abs(faces[0]-faces[1]),abs(ends[0]-ends[1]))
    ratio = total/energy
    terms = [abs(total/loss-1),abs(ratio/slope-1),symmetry/abs(loss),decimation/abs(loss)]
    ok = loss>0 and slope>0 and np.all(np.array(terms)<=[.1,.1,.01,.05])
    return dict(loss=loss,storage_integral=energy,face_integrals=faces.tolist(),
                aperture_integrals=ends.tolist(),total=ratio,aperture=gross/energy,
                other=(total-gross)/energy,log_rate=slope,errors=terms,passed=bool(ok))


def pair(root,r,dc=False):
    traces,receipts = zip(*(read(root,r,z) for z in (False,True)))
    stats,branches,raw = zip(*(o.stage(a,dc) for a in traces))
    windows = [[integrate(a,t) for t in p.prior.TIMES] for a in traces]
    # Difference of loaded and isolated powers per integrated stored energy.
    diff = {k:np.subtract(*[[v[k] for v in row] for row in windows[::-1]])
            for k in ("total","aperture","other","log_rate")}
    pole = (branches[1]-branches[0])[:,:,1].reshape(3,4,2)
    aperture = diff["aperture"]
    agree = (pole>0)&(abs(pole-aperture[:,None,None])<=.1*pole)
    rows = [v for row in windows for v in row]
    ok = (all(v["passed"] for v in rows) and all(s["passed"] for s in stats)
          and np.all(aperture>0) and np.all(agree))
    summary = dict(receipts=receipts,stages=stats,passed=bool(ok),
                   windows_passed=[v["passed"] for v in rows],
                   maximum_errors=np.max([v["errors"] for v in rows],0).tolist(),
                   increments={k:v.tolist() for k,v in diff.items()},
                   pole_range=[np.nanmin(pole),np.nanmax(pole)],agree=int(agree.sum()),
                   available=int(np.isfinite(pole).sum()),required=int(pole.size))
    return summary,branches,dict(fields=raw,flux=windows)


def compare(first,second):
    return p.prior.matched(np.asarray([first,second]))


def verify(root,details,fine,offset_from=None):
    import scipy

    base = p.PLAN.with_name("poles-si30.json.gz")
    if m.sha(base)!=json.loads(m.PLAN.read_bytes())["parent"]:
        raise ValueError("Changed parent")
    parent = json.loads(p.gzip.decompress(base.read_bytes()))
    if m.sha(p.__file__)!=parent["script"]:
        raise ValueError("Changed estimator")
    if m.sha(o.PLAN)!="a4f00dd318e10122e819bb5fdb1c283c44d9174597489c805dfe82f06d482b50":
        raise ValueError("Changed diagnostic")
    dc = offset_from is not None
    raw = {}
    earlier = [p.stage(a)[1] for a in list(p.inputs())[:2]]
    report = dict(protocol=m.sha(m.PLAN),worker=m.sha(m.__file__),script=m.sha(__file__),
                  numpy=np.__version__,scipy=scipy.__version__,
                  order="Isolated then loaded. Windows 20,40,60. Max errors closure, log-rate, "
                        "symmetry, decimation. Signed increments loaded minus isolated in c/um.",
                  complete=fine,meshes={},comparisons={},offset=dc,
                  analysis=m.sha(o.__file__),registration=m.sha(o.PLAN))
    ok = True
    previous = None
    for r in ([24,32] if fine else [24]):
        stats,branches,raw[r] = pair(root,r,dc)
        report["meshes"][r] = stats
        ok &= stats["passed"]
        if not dc or previous is not None:
            matched = report["comparisons"][r] = compare(earlier,branches)
            ok &= list(matched.values())==[48]*4+[24]
        delta = np.array(stats["increments"]["aperture"])
        if previous is not None:
            test = (delta>0)&(previous>0)&(abs(previous-delta)<=.1*delta)
            report["stable_aperture"] = test.tolist()
            ok &= bool(np.all(test))
        previous,earlier = delta,branches
    if dc:
        old = json.loads(p.gzip.decompress(offset_from.read_bytes()))
        if not fine or old["offset"] or any(report[k]!=old[k] for k in ("analysis","registration","script","protocol")):
            raise ValueError("Require complete original analysis")
        tests = []
        missing = 0
        for r,current in report["meshes"].items():
            original = old["meshes"][str(r)]
            if original["receipts"]!=list(current["receipts"]):
                raise ValueError("Different simulations")
            for a,b in zip(original["stages"],current["stages"],strict=True):
                tests.extend(np.array(b["errors"])[:,1]<=np.array(a["errors"])[:,1])
                missing += len(a.get("unavailable_window_group_method",[]))
        supported = missing==6 and all(tests) and all(v["available"]==24 for v in report["meshes"].values())
        report.update(baseline=m.sha(offset_from),forecast_not_worse=int(sum(tests)),offset_supported=supported)
        ok &= supported
    report.update(detail_sha256=p.save(details,raw),passed=bool(fine and ok))
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","output","details"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--coarse-only",action="store_true")
    parser.add_argument("--offset-from",type=Path)
    args = parser.parse_args()
    out = verify(args.root,args.details,not args.coarse_only,args.offset_from)
    p.save(args.output,out)
    print(out)
