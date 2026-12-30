"""Replay common-grid transfer, the r40 reference and their cross-comparison."""
import gzip
import json
import sys

import numpy as np

from scripts import measure_weakmesh30 as z
from scripts import solve_weakgrid30 as s
from scripts import review_weak30 as q
from scripts.measure_weak30 import DOC,ROOT,BASE,EME,MATCH,read,sha

FIX=DOC/"vector-eme-weakgrid30-phase.json"


def convert(S,g):
    return g.conj()[:,None]*S*g


def align(f,S):
    from scipy.ndimage import map_coordinates
    from scripts.measure_matched_third_eme import signed_samples
    if read(FIX)["parent"]!=sha(s.PLAN):
        raise ValueError("Changed phase plan")
    y,z=f["y"],f["z"]
    pos=np.arange(-50,51)/20
    def sample(u,j):
        axes=(y[:-1],s.g.mid(z)) if j else (s.g.mid(y),z[:-1])
        ij=np.meshgrid(*(np.interp(abs(pos),v,np.arange(len(v))) for v in axes),indexing="ij")
        a=map_coordinates(u.reshape(len(y)-1,-1),ij,order=1)
        return a*(np.sign(pos) if j else np.sign(pos)[:,None])
    gauges=[]
    checks=[]
    for i,ref in enumerate(s.r.references()):
        a,b=s.g.material(y,z,s.g.WIDTH[i])[3:5]
        u,v,h,j=[sample(x,t%2) for t,x in enumerate(np.split(
                 np.r_[f["e"][:,i],f["h"][:,i]]/np.sqrt(np.tile(np.r_[a.ravel(),b.ravel()],2)),4))]
        r=np.reshape([u,v,-j,h],(2,-1))
        field=(r/np.linalg.norm(r,axis=1)[:,None]).ravel()/np.sqrt(2)
        with np.load(EME/"arrays.npz") as old:
            base=signed_samples(old["E"][i,2],old["H"][i,2],pos)
        g=complex(*read(MATCH)["native_modes"][2+3*i]["phase_gauge"])
        err=abs(g-np.exp(-1j*np.angle(np.vdot(base,ref[2]))))
        x,y0=np.vdot(ref[2],field),np.vdot(base,g*field)
        if err>1e-12 or min(abs(x),abs(y0))<.95 or abs(np.angle(x))>1e-10 or abs(np.angle(y0))>.001:
            raise ValueError("Signed reference mismatch")
        gauges.append(g)
        checks.append([err,abs(x),np.angle(x),abs(y0),np.angle(y0)])
    a=convert(S,np.array(gauges))
    for u,v in [(abs(a),abs(S)),(a.diagonal(),S.diagonal())]:
        np.testing.assert_allclose(u,v,rtol=0,atol=1e-12)
    return a,checks


def grid(n):
    d=ROOT/f"grid-{n}"
    row=read(d/"result.json")
    p=read(d/"ports.json")
    if (row["port"]!=sha(d/"ports.json") or p["data"]!=sha(d/"modes.npz")
         or p["worker"]!=sha(s.__file__) or p["protocol"]!=sha(s.PLAN) or p["n"]!=n
         or row["fields"]!=sha(d/"traces.npz")):
        raise ValueError("Changed common-grid result")
    S,b=(np.array(x)+1j*np.array(y) for x,y in (row["face"],p["beta"]))
    with np.load(d/"modes.npz") as f,np.load(d/"traces.npz") as u:
        e,h,W=f["e"],f["h"],f["W"]
        for name,a in zip("yz",s.axes(n)):
            np.testing.assert_array_equal(f[name],a)
        scale=np.linalg.norm(e)/np.linalg.norm(h)
        drive=np.vstack([e*[-1,1],-h*scale])
        defect=s.k.relative(u["left"]-u["right"]-drive,drive)
        np.testing.assert_allclose(defect,row["residual"],atol=1e-12,rtol=0)
        for i,tag in enumerate(("left","right")):
            x,y=np.vsplit(u[tag],2)
            a,h0=e[:,i],h[:,i]
            obs=W@(x*h0[:,None]+y*a[:,None]*((2*i-1)/scale))/(2*(W@(a*h0)))
            np.testing.assert_allclose(obs,S[i],atol=1e-7,rtol=0)
        S,row["gauge_check"]=align(f,S)
    row["face_common"]=[S.real.tolist(),S.imag.tolist()]
    ports=S*np.exp(1j*np.add.outer(b,b)*np.array([0,1.,1.25,20])[:,None,None])
    for name in ("shape","beta","checks","controls","numpy","scipy"):
        row[name]=p[name]
    row.update(local=sha(d/"result.json"))
    return ports,row


def score(matrix,reference):
    return [q.score(matrix,row,i) for i,row in enumerate(reference)]


def raw(row,pair):
    S,b=(np.array(x)+1j*np.array(y) for x,y in (row["face"],row["beta"]))
    d=score(S*np.exp(1.25j*np.add.outer(b,b)),pair)
    return [[v["dT_phase_dr_rel"][1],v["pass_meep"]] for v in d]


def common():
    rows,pairs=q.replay()
    values=s.r.open_doc("index")["indices"]
    previous=[]
    for key,v in values.items():
        kind,w,box,n=key.split("-")
        if (kind=="yee" and int(n)>=72) or (kind in ("fem","flip") and int(n)>=20):
            if w=="0.5":
                previous.append([v,values[f"{kind}-0.46-{box}-{n}"]])
    if len(previous)!=10:
        raise ValueError("Incomplete independent set")
    ports=[]
    out=[]
    for n in (48,72):
        a,d=grid(n)
        previous.extend([np.array(d["beta"][0])/s.g.K+1j*np.array(d["beta"][1])/s.g.K,
                         [v["index"] for v in d["checks"]]])
        d["comparisons"]=[score(a[2],pair) for pair in pairs]
        d["raw_phase_pass"]=[raw(d,pair) for pair in pairs]
        ports.append(a)
        out.append(d)
    v=np.array(previous)
    diam=np.max(abs(v[:,None]-v),axis=(0,1))
    mesh=np.max(abs(ports[0]-ports[1]),axis=(1,2))
    fields=all(d["passed"] for d in out)
    meep=all(c["pass_meep"] for d in out for pair in d["comparisons"] for c in pair)
    controls=all(row["passed"] and row["reaction_pass"] for row in rows)
    good=bool(fields and max(mesh)<=.02 and max(diam)<=8e-5)
    return dict(protocol=sha(s.PLAN),worker=sha(s.__file__),levels=out,planes=[0,1,1.25,20],
                index_diameter=diam.tolist(),mesh=mesh.tolist(),fields=fields,meep=meep,
                propagation=good,controls=controls,all_checks=good and meep and controls)


def native():
    from compare_third_meep_step import evaluate
    receipts=[]
    for a,b in ((500,500),(460,460),(500,460),(460,500)):
        z.drive(a,b,"verify")
        receipts.append(sha(z.target(a,b)/"run.json"))
    new=evaluate(z.ROOT,EME,z.ROOT,z.GATE,MATCH)
    return new,receipts


def face(d,i):
    beta=[o["beta_measured_per_um"] for o in d["apertures"][5.]["straight"]]
    row=d["third_channel"][i]
    r=complex(*row["Meep_r"])*np.exp(-2.5j*beta[i])
    t=complex(*row["Meep_t"])*np.exp(-1.25j*sum(beta))
    return r,t,row["calibrated_modal_T"]


def mesh():
    new,refs=native()
    old=q.verify(BASE)
    shifts=[]
    straight=[]
    for i,w in enumerate((500,460)):
        r,t,p=face(old,i)
        a,b,c=face(new,i)
        shifts.append([abs(a-r),abs(abs(a)-abs(r))/abs(r),c-p,np.angle(b/t)])
        src=read(z.SRC/f"w{w}-r40-span6.0"/"receipt.json")
        v=read(z.purity(w))
        data=v["measurements"][-1]
        straight.append(dict(source=src["candidates"][0],flux=data["native_mode_fraction"],
            through=data["through_power"],net=data["net_transmission"],steps=v["actual_steps"],
            grid=v["full_grid"],drift=data["relative_temporal_complex_change"],
            backward=data["negative_incident_ratio"],aperture=v["aperture_4_to_5_complex_delta"],
            index=data["n_from_two_propagating_planes"],gate=v["physical_purity_gate"]))
    pair=new["third_channel"]
    a,d=q.get(32)
    if d["local"]!=json.loads(gzip.decompress(q.OUT.read_bytes()))["r32"]["local"]:
        raise ValueError("Changed r32 transfer")
    stable=bool(np.all(np.abs(shifts)<=[.001,.25,.005,.08]))
    comparisons=score(a[2],pair)
    return dict(protocol=sha(z.PLAN),worker=sha(z.__file__),admission=sha(z.GATE),receipts=refs,
                straight=straight,step=[q.compact(o) for o in pair],mesh=shifts,
                stable=stable,r32=comparisons,all_checks=stable and all(c["pass_meep"] for c in comparisons))


def joint():
    data=native()[0]["third_channel"]
    out={}
    for n in (48,72):
        a,d=grid(n)
        out[str(n)]=dict(common=score(a[2],data),raw_phase_pass=raw(d,data))
    return out


if __name__=="__main__":
    name=sys.argv[1]
    out={"mesh":mesh,"grid":common,"joint":joint}[name]()
    out.update(review=sha(__file__),replay=sha(q.__file__),phase_rule=sha(FIX))
    blob=json.dumps(out,separators=(",",":"),allow_nan=False).encode()
    dest=DOC/f"vector-eme-weak{name}30.json.gz"
    if dest.exists():
        if blob!=gzip.decompress(dest.read_bytes()):
            raise ValueError("Replay changed")
    else:
        with dest.open("xb") as f:
            f.write(gzip.compress(blob,mtime=0))
    print(blob.decode())
