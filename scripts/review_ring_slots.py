"""Score fixed-domain arm sensitivities without fitting phase or field scale."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts import measure_ring_slots as run, review_ring_arc as arc

sha, require, old, seam = arc.sha, arc.require, arc.old, arc.seam


def acquire(folder, case, parent, i, width):
    m=case["mesh"]
    proof=json.loads(run.PINS.read_bytes())
    require(proof["worker"]==sha(run.__file__) and proof["protocol"]==sha(run.PLAN),"Preflight changed")
    fields, info, controls = [], [], []
    for pos in (0,2):
        stage=parent["stages"][3*i+pos]
        path=folder.with_name("ring-seam")/f"r{m}-{stage['role']}.json"
        require(sha(path)==stage["receipt_sha256"] and sha(path.with_suffix(".npz"))==stage["fields_sha256"],
                "Changed control")
        controls.append(json.loads(path.read_bytes()))
        with np.load(path.with_suffix(".npz")) as f:
            if pos==0:
                ref={k:f[k] for k in ("time_um_c","projections","crop")}
                np.testing.assert_array_equal(ref["crop"],case["crop"])
            else:
                base=path.with_suffix(".npz")
            np.testing.assert_array_equal(f["time_um_c"],ref["time_um_c"])
            fields.append(arc.read_cuts(f,slice(None),ref["time_um_c"]))
    require([s["role"] for s in controls]==["straight","lower-only"],"Control order")
    for leg in ("west","east","both"):
        role=f"{leg}-{width}"
        path=folder/f"r{m}-{role}.json"
        rec=run.bind(run.arm.validate)(folder,m,role)
        operator=rec["operator"]
        prev=controls[-1]
        expected=proof[path.stem]
        require(operator["slot"]==expected and rec["material_sha256"]==expected["material"]
                and operator["links_sha256"]==expected["links"],"Changed perturbation")
        require(all(rec[k]==prev[k] for k in ("geometry","launch_sha256","source","versions")) and
                all(operator["parent"].get(k)==v for k,v in prev["operator"].items() if k!="links_sha256"),
                "Parent operator or source changed")
        stage=old.box.telemetry(path,rec,prev)
        info.append(dict(stage,mesh=m))
        with np.load(path.with_suffix(".npz")) as f,np.load(base) as control:
            for k in ("crop","time_um_c","xyz_grid","axes","permittivity_cross_section",
                      "basis_E_0","basis_E_1","basis_H_0","basis_H_1","mode_neff","mode_edge_fraction",*rec["source"]):
                np.testing.assert_array_equal(f[k],control[k])
            for k in ("permittivity_midplane","inverse_xy_midplane","reciprocal_links_midplane"):
                a,b=f[k],control[k]
                require(a.shape==b.shape and (a!=b).any(),"Missing change in "+k)
                diff=np.stack(np.nonzero(a!=b))
                x,y=diff[-2:]-np.array(a.shape[-2:])[:,None]/2
                require((y>=2*m-1).all() and (y<=2*m+width*m/1000+1).all() and
                        (leg!="west" or (x<0).all()) and (leg!="east" or (x>0).all()),"Nonlocal slot")
            fields.append(arc.read_cuts(f,slice(None),ref["time_um_c"]))
    return fields,ref,info


def scores(s,west,east,both,m,w=None):
    """Each row contains four signed comparisons and the balanced interaction ratio."""
    additive=west+east-s
    measures=[seam.measures(a,s,m,w) for a in (west,east,both)]
    measures.append(seam.measures(additive,both,m,w))
    def square(x):
        p=np.sum(abs(x)**2,axis=(2,3))
        return w@p if w is not None else p
    def norm(a):
        return np.sqrt(sum(seam.ratio(square(a[:,i:i+2]).sum(1),square(s[:,i:i+2]).sum(1))
                           for i in (0,2))/2)
    # A second check computes the second difference as two discrete increments.
    interaction=norm((both-west)-(east-s))
    delta=norm(both-s)
    for error,row in ((delta,measures[2]),(norm(west-s),measures[0]),(norm(east-s),measures[1])):
        np.testing.assert_allclose(error,row[:,1],atol=1e-14,rtol=1e-10)
    cross=seam.ratio(interaction,delta)
    return np.column_stack([*measures,cross])


def summary(a,mask):
    require(a.shape==(54,17) and mask.shape==(54,), "Missing windows")
    rows=a[mask]
    finite=np.isfinite(rows).all(axis=1)&(rows[:,[3,7,11,15]]!=0).all(axis=1)
    ok=(abs(rows[:,:16].reshape(-1,4,4)[:,:,:2])<=[.05,.15]).all(axis=2)
    additive=finite&ok[:,3]&(rows[:,16]<=.1)
    decisive=additive&~ok[:,2]
    w,e=rows[:,1],rows[:,5]
    ranges=[[float(v.min()),float(v.max())] for v in rows[finite][:,[1,5,9,13,16]].T] if finite.any() else None
    return [int(len(rows)),int((~finite).sum()),*[int(x) for x in (ok&finite[:,None]).sum(axis=0)],
            int(additive.sum()),int(decisive.sum()),int((decisive&(w>2*e)).sum()),
            int((decisive&(e>2*w)).sum()),ranges]


def reduce(fields,ref,case,record,saved):
    t=ref["time_um_c"]
    phase,pulse=arc.kernels(t,case)
    inc=[old.fit.incident(ref,wave) for wave in old.fit.WAVES]
    seam.close(inc,[complex(*v) for v in case["incident_ri"]])
    scale=np.repeat(inc,18)
    eligible=np.array(list(record["status"]+record["status"][:18]))!="-"
    masks=[eligible,eligible&np.tile(record["isolated"],3)]
    details,counts=[],[]
    for i in range(7):
        for k,(u,z) in enumerate(([slice(*q) for q in case["crop"]], [slice(None)]*2)):
            a,*other=[v[:,i,:,u,z] for v in fields]
            raw=[f.astype(float)-a for f in other]
            spec=[arc.transform(f,phase,scale) for f in raw]
            values=np.vstack((scores(*spec,case["mesh"]),scores(*raw,case["mesh"],pulse)))
            np.testing.assert_allclose(values[:,3],np.array(saved[i][k],float)[:,3],atol=1e-15,rtol=2e-6)
            counts.append([[summary(values,keep&section) for section in (np.arange(54)<36,np.arange(54)>=36)]
                           for keep in masks])
            details.append(np.where(np.isfinite(values),values,None).tolist())
    return details,counts


def report(folder):
    parent=old.load(arc.PARENT)
    archive=folder.with_name("ring-seam")/"full.json.gz"
    require(json.loads(run.PLAN.read_bytes())["seam"]==sha(arc.PARENT) and sha(archive)==parent["full"]
            and parent["script"]==sha(seam.__file__) and parent["worker"]==sha(run.seam.__file__)
            and parent["protocol"]==sha(run.seam.PLAN)
            and sha(old.box.OUTPUT)==json.loads(run.seam.PLAN.read_bytes())["box"],"Changed seam")
    ids={s["acquisition_id"] for s in parent["stages"]}
    stages,rows,full=[],[],[]
    for i,(case,row,saved) in enumerate(zip(old.load(old.box.OUTPUT)["records"],parent["records"],
                                             old.load(archive),strict=True)):
        require(case["mesh"]==row["mesh"]==(24,28)[i],"Changed mesh")
        for width in (250,500):
            fields,ref,info=acquire(folder,case,parent,i,width)
            for s in info:
                require(s["acquisition_id"] not in ids,"Reuse")
                ids.add(s["acquisition_id"])
            stages.extend(info)
            detail,counts=reduce(fields,ref,case,row,saved)
            del fields
            full.append(detail)
            rows.append(dict(mesh=case["mesh"],width_nm=width,counts=counts))
            print(case["mesh"],width,[s[:10] for s in counts[6][0]],flush=True)
    path=folder/"full.json.gz"
    old.write(path,full)
    return dict(rows=rows,stages=stages,worker=sha(run.__file__),script=sha(__file__),protocol=sha(run.PLAN),
                preflight=sha(run.PINS),full=sha(path),planes_um=run.seam.OFFSETS.tolist(),
                order="Plane then narrow/wide, primary/isolated, spectral/pulse. n, invalid, passes for W/S E/S X/S "
                      "and (W+E-S)/X, additive including interaction, decisive, west and east dominant among decisive. "
                      "Last: ranges of four field errors and interaction. Full by case/plane+crop/window, four "
                      "quartets (B-A)/abs(B), balanced E,H error, A and B signed flux then interaction.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    old.write(args.output,report(args.folder))
