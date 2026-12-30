"""Reproduce the original weak port, test a half-cell shift and compare the independent junction."""
import gzip
import json

import numpy as np

from scripts import measure_weak30 as m
from scripts import solve_weak30 as k
from scripts.check_weak_transfer import score

OUT=m.DOC/"vector-eme-weak30.json.gz"
RULE=m.DOC/"vector-eme-weak30-reaction.json"


def reaction(u,v,w):
    def cross(a,b):
        return np.sum(w*(a[0]*b[3]-a[1]*b[2]))
    return (cross(u,v)-cross(v,u))/(2*cross(v,v))


def control(width,base,rows):
    def sample(folder):
        with np.load(folder/"aperture-5.npz") as f:
            if f["x_um"][0]!=-1.25 or f["times_um_c"][-1]!=96.828125:
                raise ValueError("Changed Fourier sample")
            return f["fields"][-1,0],f["weights"]
    v,w=sample(m.BASE/f"THIRD-{width}-{width}")
    diff=[]
    for folder,row in zip([m.BASE,m.ROOT],rows,strict=True):
        u,t=sample(folder/base)
        np.testing.assert_array_equal(t,w)
        r=reaction(u,v,w)
        a=complex(*row["Meep_r"])
        diff.append([abs(r-a),abs(abs(r)-abs(a))/abs(a)])
    return diff,bool(np.all(np.array(diff)<=[.001,.25]))


def translate(r,t,beta,d):
    a,b=beta
    return r*np.exp(-2j*a*d),t*np.exp(-1j*(a-b)*d)


def align(a,b,beta,d):
    r,t=translate(complex(*b["Meep_r"]),complex(*b["Meep_t"]),beta,d)
    v=complex(*a["Meep_r"])
    differences=[abs((abs(r)-abs(v))/abs(v)),abs(r-v),b["calibrated_modal_T"]-a["calibrated_modal_T"]]
    return dict(b,Meep_r=[r.real,r.imag],Meep_t=[t.real,t.imag]),differences


def verify(stage):
    from compare_third_meep_step import evaluate
    d=evaluate(stage,m.EME,m.DOC,m.DOC/"vector-eme-third-meep-source-refinement.json",m.MATCH)
    if d["reduction_source_sha256"]!=m.read(m.STEP)["reduction_source_sha256"]:
        raise ValueError("Changed reference reduction")
    return d


def compact(row):
    return {name:row[name] for name in ["Meep_r","Meep_t","calibrated_modal_T","reflection_floor",
           "native_MPB_R","native_MPB_T","native_total_axial_T","aperture_r_change","aperture_t_change"]}


def replay():
    if m.read(RULE)["plan"]!=m.sha(m.PLAN):
        raise ValueError("Changed protocol")
    old,new=verify(m.BASE),verify(m.Paths())
    original=m.read(m.STEP)
    rows=[]
    corrected=[]
    for i,(a,b) in enumerate(zip(old["third_channel"],new["third_channel"],strict=True)):
        for key,val in compact(a).items():
            np.testing.assert_allclose(val,original["third_channel"][i][key],rtol=0,atol=1e-12)
        width=b["input_width_nm"]
        base=f"THIRD-{width}-{960-width}"
        shifted=m.ROOT/base
        stamp=m.read(shifted/"shift.json")
        if stamp["key"]!=m.identity(width) or stamp["receipt"]!=m.sha(shifted/"receipt.json"):
            raise ValueError("Inconsistent translation")
        with np.load(shifted/"epsilon.npz") as u,np.load(m.BASE/base/"epsilon.npz") as v:
            change=abs(u["epsilon"]-v["epsilon"])
            zero=u["x"]==0
            if change[zero].max()<=1e-6 or change[~zero].max()>1e-6:
                raise ValueError("Shift not isolated")
        beta=[o["beta_measured_per_um"] for o in old["apertures"][5.]["straight"]]
        adjusted,diff=align(a,b,beta[::1-2*i],m.shift(width))
        corrected.append(adjusted)
        ok=all(row["criteria"][q] for row in [a,b] for q in ["launch","aperture_t","late","resolved_reflection"])
        cross,agrees=control(width,base,[a,b])
        rows.append(dict(stage=m.sha(shifted/"shift.json"),raw=compact(b),material_delta=change.max(),
                         reaction=cross,reaction_pass=agrees,
                         physical=ok,deltas=diff,passed=bool(ok and np.all(np.abs(diff)<=[.25,.001,.005]))))
    return rows,[original["third_channel"],corrected]


def get(r):
    folder=m.ROOT/f"krylov-{r}"
    a=m.read(folder/"result.json")
    if a["plan"]!=m.identity(500) or a["worker"]!=m.sha(k.__file__) or a["r"]!=r:
        raise ValueError("Changed solver")
    s,b=[np.array(x)+1j*np.array(y) for x,y in [a["face"],a["beta"]]]
    ports=s*np.exp(1j*np.add.outer(b,b)*np.array([0,1.,1.25,20])[:,None,None])
    summary={name:a[name] for name in ("face","beta","residuals","residual","parity","replay","flux","project",
             "reciprocity","passed","peak","numpy","scipy")}
    summary.update(local=m.sha(folder/"result.json"))
    return ports,summary


def dual(r,face):
    """Replay checkpoints by QR, then project with transpose inverse iteration."""
    from scipy.sparse import eye
    from scipy.sparse.linalg import splu
    folder=m.ROOT/f"krylov-{r}"
    row=m.read(folder/"result.json")
    matrices,q,p=k.restricted(r)
    modes,beta=k.port(r)
    l=np.linalg.norm(modes,axis=(1,2))
    e,h=[v[2::3].T for v in modes]
    u=q.T@e
    d=np.vstack([u*[-1,1],-(p.T@h)*(l[0]/l[1])])
    blocks=[]
    for j in range(len(row["residuals"])):
        path=folder/f"{j}.npz"
        stamp=m.read(folder/f"{j}.json")
        if stamp["fields"]!=m.sha(path) or any(row[key]!=v for key,v in stamp["key"].items()):
            raise ValueError("Changed Krylov checkpoint")
        with np.load(path) as f:
            blocks.append((f["left"],f["right"]))
    a,b=map(np.hstack,zip(*blocks))
    v,t=np.linalg.qr(a+b)
    coef=np.linalg.solve(t,v.conj().T@d)
    errors=[]
    for i,(A,B) in enumerate(matrices):
        c=(A@B).T.tocsc()
        z=u[:,i].conj()
        lu=splu(c-beta[i]**2*(1+1e-7j)*eye(len(z),format="csc"))
        for _ in range(3):
            z=lu.solve(z)
            z/=np.linalg.norm(z)
        del lu
        s=(z@np.vsplit((a if i==0 else -b)@coef,2)[0])/(z@u[:,i])
        errors.extend([np.linalg.norm(c@z/beta[i]**2-z),max(abs(face[i]-s))])
    return errors


def review():
    rows,pairs=replay()
    x,c=get(24)
    y,d=get(32)
    c["dual"],d["dual"]=dual(24,x[0]),dual(32,y[0])
    mesh=np.max(abs(x-y),axis=(1,2))
    tests=[[score(y[2],obj,i) for i,obj in enumerate(pair)] for pair in pairs]
    prior=json.loads(gzip.decompress((m.DOC/"vector-eme-weak-transfer.json.gz").read_bytes()))
    better=[bool(v["dT_phase_dr_rel"][-1]<w["dT_phase_dr_rel"][-1])
            for v,w in zip(tests[0],prior["comparisons"],strict=True)]
    return dict(protocol=m.sha(m.PLAN),reaction=m.sha(RULE),solver=m.sha(k.__file__),driver=m.sha(m.__file__),
                review=m.sha(__file__),r24=c,r32=d,planes=[0,1,1.25,20],mesh=mesh.tolist(),
                alignment=rows,order="original, translated back / 500, 460 nm",comparisons=tests,
                relative_improved=better,
                all_checks=bool(c["passed"] and d["passed"] and max(c["dual"]+d["dual"])<=1e-7
                     and max(mesh)<=.02 and all(better)
                     and all(v["pass_meep"] for t in tests for v in t)
                     and all(o["passed"] and o["reaction_pass"] for o in rows)))


if __name__=="__main__":
    blob=json.dumps(review(),separators=(",",":"),allow_nan=False).encode()
    if OUT.exists():
        if blob!=gzip.decompress(OUT.read_bytes()):
            raise ValueError("Changed replay")
    else:
        with OUT.open("xb") as f:
            f.write(gzip.compress(blob,mtime=0))
    print(blob.decode())
