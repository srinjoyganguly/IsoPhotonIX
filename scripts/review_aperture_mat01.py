"""Signed instantaneous lead overlap, straight launch controls and paired pole tests."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
from scripts import aperture_mat01 as a, basis_mat01 as b, review_flux_si30 as old

f = a.f
FLUX = a.PLAN.parents[2]/"datasets/si30/flux"
STARTS = (20,40,60)
REPLAY = "90866901d4ce0db2c681088804a2917f40dead16d27ba36c44c10a969164b953"


def metadata(root, r):
    spec = json.loads(a.PLAN.read_bytes())
    if (f.sha(a.PLAN)!=a.PIN or spec["worker"]!=f.sha(f.__file__) or r not in (24,32)):
        raise ValueError("Protocol or worker")
    stamp = dict(sampler=f.sha(a.__file__),registration=a.PIN,numpy=np.__version__,
                 worker=spec["worker"],library=f.LIBRARY,protocol=f.sha(f.PLAN),version="1.35.0")
    a.verify_pilots(root,stamp)
    return stamp


def product(e, h, w):
    return np.sum((e[...,0,:,:]*h[...,3,:,:]-e[...,1,:,:]*h[...,2,:,:])*w,axis=(-2,-1))


def basis(root, r):
    file = root/f"basis{r}.npz"
    receipt = root/f"basis{r}.json"
    key = dict(metadata(root,r),basis=f.sha(b.__file__),r=r,sha=f.sha(file))
    if json.loads(receipt.read_bytes())!=key:
        raise ValueError("Modified lead basis")
    with np.load(file) as v:
        xyz = [v[k] for k in ("y","z","w")]
        q, info = v["fields"], v["info"]
    y,z,w = xyz
    if (q.shape!=(3,2,4,len(y),len(z)) or w.shape!=(len(y),len(z)) or not np.all(w>=0)
            or abs(w.sum()-1.875)>1e-12 or not np.isfinite(q).all() or not np.isfinite(info).all()):
        raise ValueError("Invalid aperture grid")
    np.testing.assert_allclose(info[:,:,0],np.array([[.64,.61,.67]]*2).T,atol=1e-8,rtol=0)
    ratio = np.sqrt(np.sum(q.imag**2,(2,3,4))/np.sum(q.real**2,(2,3,4)))
    c = product(q.real,q.real,w)
    good = np.all((info[:,:,1]>1.44)&(info[:,:,2]>0)&(ratio<.01)&(c>0))
    return xyz,q.real,dict(sha=f.sha(receipt),info=info,imaginary=ratio,power=c,passed=bool(good))


def overlaps(field, mode, w):
    # Field shape (time, plane, component, y, z), mode swaps time for frequency.
    c = product(mode,mode,w)
    if not np.all(c>0):
        raise ValueError("Require forward power")
    first = product(field[:,None],mode,w)
    second = product(mode,field[:,None],w)
    signed = first*second/c
    forward,back = ((first+s*second)**2/(4*c) for s in (1,-1))
    np.testing.assert_allclose(signed,forward-back,atol=1e-14,rtol=1e-12)
    return np.concatenate([product(field,field,w)[...,None]]+
                          [v.transpose(0,2,1) for v in (signed,forward,back)], axis=-1)


def read(root, r, case, grid, mode):
    folder = root/f"r{r}-{case}"
    path = folder/"run.json"
    rec = json.loads(path.read_bytes())
    ring = case in a.RING
    expected = dict(metadata(root,r),resolution=r,case=case,data=f.sha(folder/"data.npz"),
                    dt=.5/r,steps=int((320.25 if ring else 120)*2*r))
    if any(rec[k]!=v for k,v in expected.items()) or len(rec["cpu"])!=1:
        raise ValueError("Changed acquisition")
    if rec["resume"] is None:
        if rec["start"]!=0:
            raise ValueError("Missing resume record")
    else:
        step = rec["start"]
        paths = [p for p in folder.glob(f"{step}-*/state.json") if f.sha(p)==rec["resume"]]
        if len(paths)!=1 or not 0<step<rec["steps"]:
            raise ValueError("Unverified restart")
        path0 = paths[0]
        split = json.loads(path0.read_bytes())
        prefix = {k:h for k,h in rec["parts"].items() if int(k.split("-")[0])<=step}
        if (split["parts"]!=prefix or split["step"]!=step
                or any(split[k]!=v for k,v in expected.items() if k not in ("dt","steps","data"))
                or any(f.sha(path0.with_name(k))!=split["files"][k] for k in ("trace.npy","fields.h5"))):
            raise ValueError("Restart no longer matches")
    with np.load(folder/"data.npz") as data:
        rows = data["rows"]
        for k,v in zip(("y","z","w"),grid):
            np.testing.assert_array_equal(data[k],v)
    if rows.shape!=((1283,15) if ring else (961,3)) or not np.isfinite(rows).all():
        raise ValueError("Invalid scalar trace")
    np.testing.assert_array_equal(rows[:,0],np.arange(len(rows))/8)
    if ring:
        prior = a.reference(r,case)
        if rows[:,:13].tobytes()!=prior.tobytes() or not np.all(rows[:,11:13]==rows[:,-1:]):
            raise ValueError("Changed signed flux")
    values = []
    for name,h in rec["parts"].items():
        if not re.fullmatch(r"\d+-\d+\.npy",name) or f.sha(folder/name)!=h:
            raise ValueError("Modified field record")
        v = np.load(folder/name,mmap_mode="r")
        if v.dtype!=float or v.shape[1:]!=mode.shape[1:] or not np.isfinite(v).all():
            raise ValueError("Invalid sample")
        values.extend(overlaps(v[i:i+16],mode,grid[2]) for i in range(0,len(v),16))
        time = int(name.split("-")[0])/(2*r)-(160 if ring else 0)
        if sum(map(len,values))!=int(time*8+1):
            raise ValueError("Interrupted record")
    return rows,np.concatenate([rows[:,-2:,None],np.concatenate(values)],axis=-1),f.sha(path)


def controls(q):
    # q indexed by launch, plane, observable. Use only the central pulse for correction.
    native = q[:,:,0]
    factor = native[0]/q[0,:,1]
    total = q[:,:,1]*factor
    guided = q[:,:,2]*factor
    ratio = q[:,:,8]/q[:,:,5]
    drift = abs(guided[:,0]-guided[:,1])/native[:,1]
    tests = [np.all((native>0)&(total>0)&(guided>0)), np.all(abs(factor-1)<=.1),
             np.all(abs(total/native-1)<=.05), np.all(abs(guided/native-1)<=.05),
             np.all((ratio>=0)&(ratio<=.01)), np.all(drift<=.05)]
    return dict(raw=q,factor=factor,checks=np.asarray(tests),passed=bool(all(tests)))


def windows(rows, powers):
    out = []
    for start in STARTS:
        cut = slice(8*start,8*(start+100)+1)
        values = np.trapezoid(powers[cut],dx=.125,axis=0)
        energy = np.trapezoid(rows[cut,4],dx=.125)
        out.append(2*values/energy)
    return np.array(out)


def decisions(increments, poles):
    q = increments.reshape(3,-1,1)
    p = poles.reshape(3,1,8)
    return (p>0)&(abs(q-p)<=.1*p)


def archived(label, original, r):
    data = gzip.decompress((FLUX.parent/f"{label}-detail-main.json.gz").read_bytes())
    if sha256(data).hexdigest()!=original["detail_sha256"]:
        raise ValueError("Different reference poles")
    detail = json.loads(data)[str(r)]
    pairs = np.array([[[np.nan if z is None else z[0][1] for group in window["poles"] for z in group[:2]]
                       for window in load] for load in detail["fields"]])
    return pairs[1]-pairs[0]


def reconcile(r, native, raw, adjusted):
    results = {}
    spec = json.loads(a.PLAN.read_bytes())
    for label in ("flux","offset"):
        file = a.PLAN.with_name(label+"-si30.json.gz")
        if f.sha(file)!=spec[label]:
            raise ValueError("Changed reference")
        original = json.loads(gzip.decompress(file.read_bytes()))
        stats,branches,detail = old.pair(FLUX,r,label=="offset")
        reference = original["meshes"][str(r)]
        check = json.loads(json.dumps(stats))
        flags = ["passed","fail","unavailable_window_group_method"]
        if (original["script"]!=f.sha(old.__file__) or original["analysis"]!=f.sha(old.o.__file__)
                or any(check[k]!=reference[k] for k in reference if k not in ("stages","pole_range"))
                or any(x.get(k)!=y.get(k) for x,y in zip(stats["stages"],reference["stages"])
                       for k in flags)):
            raise ValueError("Original comparison changed")
        d = stats["increments"]
        np.testing.assert_allclose(d["aperture"],native[:,1],rtol=1e-12,atol=1e-14)
        p = archived(label, original, r)
        current = (branches[1]-branches[0])[:,:,1].reshape(3,8)
        np.testing.assert_array_equal(np.isfinite(current),np.isfinite(p))
        total = np.array(d["total"])
        tests = dict(available=stats["available"],required=p.size,previous=stats["passed"],
                     original_global=original["passed"],maximum_shift=np.nanmax(abs(p-current)))
        for key,v in dict(all_faces=total,native=native,uncorrected=raw,corrected=adjusted).items():
            accepted = decisions(v,p)
            np.testing.assert_array_equal(accepted,decisions(v,current))
            tests[key] = accepted.sum((0,2)).reshape(v.shape[1:])
        results[label] = tests
    faces = np.array([[np.array(v["face_integrals"])/v["storage_integral"] for v in row]
                      for row in detail["flux"]])
    change = (faces[1]-faces[0]).reshape(3,3,2).sum(axis=2)
    np.testing.assert_allclose(change.sum(axis=1),total,rtol=1e-12,atol=1e-14)
    change[:,0] -= native[:,1]
    return dict(tests=results,outside=change)


def inspect(root, r):
    grid,mode,measured = basis(root,r)
    hashes,inputs,loads = {},[],[]
    for case in a.GUIDE+a.RING:
        rows,q,hashes[case] = read(root,r,case,grid,mode)
        if case in a.GUIDE:
            inputs.append(np.trapezoid(q,dx=.125,axis=0))
        else:
            loads.append(windows(rows,q))
    ctrl = controls(np.array(inputs))
    v = loads[1]-loads[0]
    native,raw = v[:,:,0],v[:,:,2:5]
    guided = raw*ctrl["factor"][:,None]
    compare = reconcile(r,native,raw,guided)
    motion = np.c_[native,guided.reshape(3,-1)]
    tests = [np.all(motion>0),np.all(abs(native[:,0]/native[:,1]-1)<=.05),
             np.all(abs(guided[:,0]/guided[:,1]-1)<=.05),
             np.all(abs(guided/guided[:,:,:1]-1)<=.05),np.all(abs(guided/native[:,:,None]-1)<=.05)]
    gates = [measured["passed"],ctrl["passed"],all(tests)]
    return dict(basis=measured,acquisitions=hashes,controls=ctrl,rates=loads,drift=np.array(tests),
                passed_overlap=bool(all(gates)),**compare), motion


def review(root):
    protocol = a.PLAN.with_name("aperture-mat01-estimator.json")
    if f.sha(protocol)!=REPLAY or json.loads(protocol.read_bytes())["plan"]!=a.PIN:
        raise ValueError("Replay protocol")
    coarse,low = inspect(root,24)
    fine,high = inspect(root,32)
    mesh = abs(low/high-1)
    qualified = bool(coarse["passed_overlap"] and fine["passed_overlap"] and np.all(mesh<=.1))
    passed = qualified and all(t["previous"] and t["original_global"] and np.all(t["corrected"]==t["required"])
                               for v in (coarse,fine) for t in v["tests"].values())
    return dict(coarse=coarse,fine=fine,mesh=mesh,qualified_overlap=qualified,passed=passed,
                code=f.sha(__file__),registration=a.PIN,replay=REPLAY)


if __name__=="__main__":
    report = review(Path(sys.argv[1]))
    content = json.dumps(report,separators=(",",":"),allow_nan=False,default=lambda x:x.tolist())
    with Path(sys.argv[2]).open("xb") as stream:
        stream.write(gzip.compress(content.encode(),mtime=0))
