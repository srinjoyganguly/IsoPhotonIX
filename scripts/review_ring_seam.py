"""Translate the observation plane without moving the west tangent or retiming a pulse."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts import measure_ring_seam as run, review_ring_single as old

sha,require,close = old.sha,old.require,old.close
SINGLE = run.single.RULE.with_name("ring-single.json.gz")


def capture(folder,case,closed):
    m = case["mesh"]
    stages,fields = [],[]
    for role,stage in zip(run.ROLES,[*case["stages"][:2],closed],strict=True):
        prior = "ring-single-repeat" if role == run.single.ROLE else "ring-box"
        path = folder/f"r{m}-{role}.json"
        before = folder.with_name(prior)/path.name
        require(stage["role"]==role and sha(before)==stage["receipt_sha256"]
                and sha(before.with_suffix(".npz"))==stage["fields_sha256"],"Changed parent")
        prev = json.loads(before.read_bytes())
        rec = run.bind(run.arm.validate)(folder,m,role)
        meta = old.box.telemetry(path,rec,prev)
        require(all(rec[k]==prev[k] for k in ("geometry","source","operator","material_sha256",
                                             "launch_sha256","versions")), "Changed fields protocol")
        with np.load(path.with_suffix(".npz")) as now, np.load(before.with_suffix(".npz")) as last:
            for key in ("time_um_c","crop","projections"):
                np.testing.assert_array_equal(now[key],last[key])
            expected = last["xyz_grid"][6]+np.array([[0,y*m,0] for y in run.OFFSETS])[:,None,None,:]
            close(now["xyz_grid"],expected)
            close(now["axes"],np.tile((0,2),(7,1)))
            if not fields:
                ref = {k:now[k] for k in ("time_um_c","projections","crop")}
                close(ref["crop"],case["crop"])
            close(now["time_um_c"],ref["time_um_c"])
            before_field = last["cuts"][:,6].astype(float)
            a = now["cuts"]
            require(a.shape==(len(ref["time_um_c"]),7,4,*expected.shape[1:3]) and np.isfinite(a).all()
                    and a.dtype==np.float32 and np.any(a,axis=(0,2,3,4)).all(),"Invalid cut")
            err = float(np.linalg.norm(a[:,3]-before_field)/np.linalg.norm(before_field))
            require(err<=1e-6,"Changed central cut")
            stages.append(dict(**meta,relative=err))
            fields.append(a)
    return stages,ref,fields


def ratio(x,y):
    return np.divide(x,y,out=np.full(x.shape,np.nan),where=y!=0)


def measures(o,s,m,weights=None):
    """Matched E and H in the local (inward, upward) basis, normal −y."""
    def integrate(a):
        return weights@a if weights is not None else a
    def norm(v):
        return integrate(np.sum(abs(v)**2,axis=(1,2,3)))
    def signed(x,y):
        a = (x[:,0]*y[:,3].conj()-x[:,1]*y[:,2].conj()).real.sum((1,2))
        return integrate(a)/m**2*(1 if weights is not None else .5)
    qo,qs = signed(o,o),signed(s,s)
    diff,mid = s-o,(s+o)/2
    # Bilinear expansion tests both real pulse transport and complex conjugation.
    close(qs-qo,signed(diff,mid)+signed(mid,diff))
    errors = [ratio(norm(diff[:,i:i+2]),norm(s[:,i:i+2])) for i in (0,2)]
    return np.stack([ratio(qs-qo,abs(qs)),np.sqrt(sum(errors)/2),qo,qs],axis=1)


def reduce(fields,ref,case,prior):
    t = ref["time_um_c"]
    m = case["mesh"]
    incident = [old.fit.incident(ref,w) for w in old.fit.WAVES]
    close(incident,[complex(*z) for z in case["incident_ri"]])
    phase = np.stack([old.fit.window(t,case["centre_um_c"]+d,h,w)/inc
                      for w,inc in zip(old.fit.WAVES,incident,strict=True) for h,d in old.windows])
    weights = abs(phase[:18]*incident[0])**2/(t[1]-t[0])
    def aperture(i,u,z):
        a,b,c = [f[:,i,:,u,z].astype(float) for f in fields]
        def transform(x):
            flat = x.reshape(len(t),-1)
            return (phase.real@flat+1j*(phase.imag@flat)).reshape(len(phase),*x.shape[1:])
        o,s = b-a,c-a
        return np.vstack([measures(transform(o),transform(s),m),measures(o,s,m,weights)])
    narrow = [slice(*q) for q in case["crop"]]
    values = np.array([[aperture(i,*narrow),aperture(i,slice(None),slice(None))]
                       for i in range(7)])
    # Compare both signed fluxes, both crops and the exact original windows.
    np.testing.assert_allclose(values[3,:,:,2:].transpose(1,0,2),np.array(prior["apertures"])[:,:,6:8],
                               rtol=2e-6,atol=1e-15)
    return values


def summary(values,prior):
    eligible = np.array(list(prior["status"]+prior["status"][:18]))!="-"
    isolated = np.tile([p["isolated"] for p in prior["single"]],3)
    def count(mask):
        result = []
        for select in (np.arange(len(mask))<36,np.arange(len(mask))>=36):
            a = values[:,:,mask & select,:2]
            good = np.isfinite(a)
            passed = good & (abs(a)<=np.array([.05,.15]))
            joint = passed.all(-1)
            result.append(dict(n=a.shape[2],missing=(~good.all(-1)).sum(2).tolist(),
                within=passed.sum(2).tolist(),joint=joint.sum(2).tolist(),
                upstream_all=joint[:3].all(0).sum(1).tolist(),all_fail=(good.all(-1)&~joint).all(0).sum(1).tolist()))
        return result
    return dict(mesh=prior["mesh"],status=prior["status"],primary=count(eligible),
                with_single=count(eligible&isolated),isolated=isolated[:18].tolist())


def report(folder):
    plan = json.loads(run.PLAN.read_bytes())
    path = folder.with_name("ring-single-repeat")/"full.json.gz"
    require(sha(SINGLE)==plan["single"] and sha(old.box.OUTPUT)==plan["box"],"Changed controls")
    parent = old.load(SINGLE)
    require(sha(path)==parent["full"] and sha(old.__file__)==parent["script"] and
            parent["windows"]==list(map(list,old.windows)) and parent["wave_um"]==list(old.fit.WAVES),
            "Unmatched clock or reduction")
    full,records,stages = [],[],[]
    ids = {s["acquisition_id"] for s in parent["stages"]}
    for case,prior,stage in zip(old.load(old.box.OUTPUT)["records"],old.load(path),parent["stages"],strict=True):
        require(case["mesh"]==prior["mesh"],"Different mesh")
        info,ref,fields = capture(folder,case,stage)
        for s in info:
            require(s["acquisition_id"] not in ids,"Repeated acquisition")
            ids.add(s["acquisition_id"])
        values = reduce(fields,ref,case,prior)
        del fields
        row = summary(values,prior)
        print(row["mesh"],[s["relative"] for s in info],row["primary"],flush=True)
        full.append(np.where(np.isfinite(values),values,None).tolist())
        records.append(row)
        stages.extend(info)
    data = folder/"full.json.gz"
    old.write(data,full)
    return dict(protocol=sha(run.PLAN),script=sha(__file__),worker=sha(run.__file__),full=sha(data),
        offsets_um=run.OFFSETS.tolist(),stages=stages,records=records,
        order="Spectrum then pulse. n per cut and aperture. Arrays by y then narrow/wide. Within flux then E/H. upstream_all and all_fail by aperture.",
        fields="Full by mesh/y/aperture/window, original order. Signed (S-O)/abs(S), balanced error, O flux, S flux. Null undefined.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    old.write(args.output,report(args.folder))
