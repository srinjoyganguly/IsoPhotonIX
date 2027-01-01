"""Replay native receiver coefficients on simultaneous sheet monitor samples."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts import mirror_weak01 as mirror, wire_weak01 as wire

PLAN = "899fec7d5b79a0e789e65e7da6f1b642cb919404cf0f9204432d98efa7e82812"
RULE = "062f112eb4839bb0a2b4e21c05c8051a262102a2eb1e9b78403cd39adaccde99"
ISOLATED = "b57b052a815e27cfdfd83c9d60cd1494f081f3b7af279cb8597bf5814c025083"
ROOT = Path("datasets/weak01/isolated")
X = (-1.25,1.25)


def flux(mp,sim,stride):
    from measure_vector_step_meep import FREQ
    return [sim.add_flux(FREQ,0,1,mp.FluxRegion(center=mp.Vector3(x),size=mp.Vector3(0,5,5),
               direction=mp.X),decimation_factor=stride) for x in X]


def pack(mp,mon,x,r,fields):
    """Layout is specific to this validated serial native binary and geometry."""
    cs = [mp.Ey,mp.Ez,mp.Hy,mp.Hz]
    if fields.shape!=(2,4,5*r+2,5*r+2):
        raise ValueError("Support")

    def chunks(obj,e):
        while obj:
            wt,bounds = 1,[]
            for d in (mp.X,mp.Y,mp.Z):
                a,b = obj._is.in_direction(d),obj.ie.in_direction(d)
                n = (b-a)//2+1
                wt = np.multiply.outer(wt,mirror.line(obj,d,n))
                start = int(2*x*r)-1 if d==mp.X else -5*r-1
                if a<start or (a-start)%2:
                    raise ValueError("Stagger")
                j = (a-start)//2
                bounds.append(slice(j,j+n))
            # Even mirrors. Ey,Hz reverse across y. Ez,Hy reverse across z.
            mask = 1 if obj.c in (mp.Ey,mp.Hz) else 2
            sign = -1 if obj.sn&mask else 1
            a = fields[:,cs.index(obj.c)][tuple(bounds)]*(sign*obj.stored_weight)
            if obj.N!=a.size or a.shape!=wt.shape or obj.include_dV_and_interp_weights!=e or obj.dV1!=0:
                raise ValueError("Weights")
            if e:
                a *= wt*obj.dV0
            yield a.ravel()
            obj = obj.next_in_dft
    return [np.concatenate(list(chunks(obj,e))) for obj,e in ((mon.E,True),(mon.H,False))]


def pilot(mp,r):
    from measure_vector_step_meep import FREQ,CLAD
    v = mp.Vector3
    src = mp.Source(mp.GaussianSource(FREQ,fwidth=.22,cutoff=3.5),component=mp.Ey,center=v(-1.875,.375,.375))
    geom = {} if r==8 else wire.f.model.geometry(mp,r,(.46,.46))
    sim = mp.Simulation(cell_size=v(6,6,6),resolution=r,k_point=v(),sources=[src],
        default_material=mp.Medium(epsilon=CLAD),symmetries=[mp.Mirror(mp.Y),mp.Mirror(mp.Z)],
        boundary_layers=[mp.PML(h,direction=d) for h,d in zip((.625,.5,.5),(mp.X,mp.Y,mp.Z))],**geom)
    mon = flux(mp,sim,1)
    cs = [mp.Ey,mp.Ez,mp.Hy,mp.Hz]
    df = [[sim.add_dft_fields(cs,[FREQ],center=v(x+j/(2*r)),size=v(0,5,5),decimation_factor=1)
           for j in (-1,1)] for x in X]
    out = []
    try:
        sim.run(until_after_sources=5)
        for x,p,duo in zip(X,mon,df):
            fields = np.array([[sim.get_dft_array(d,c,0).squeeze() for c in cs] for d in duo])
            data = sim.get_flux_data(p)
            out.append([np.linalg.norm(b-a)/np.linalg.norm(a)
                        for a,b in zip(data,pack(mp,p,x,r,fields),strict=True)])
    finally:
        sim.reset_meep()
    if not np.max(out)<=1e-8:
        raise ValueError(("Live readback",out))
    return out


def mode(mp,s,sim,h,w):
    from check_third_meep_source import POLS,external,joint
    from measure_vector_step_meep import FREQ,CLAD
    v = mp.Vector3
    t = np.arange(-50,51)/20
    vol = mp.Volume(center=v(X[0]),size=v(0,5,5))
    ref = np.array([[joint(f) for f in external(p,w/1000,t)] for p in (s.m.EME,s.z.REF)])
    rows,fields = [],[]
    for b in (1,2):
        a = sim.get_eigenmode(FREQ,mp.X,vol,b,v(),parity=mp.EVEN_Y+mp.EVEN_Z,resolution=h,eigensolver_tol=1e-12)
        fields.append(joint(np.array([[[a.amplitude(v(X[0],y,z),c) for z in t] for y in t] for c in POLS])))
        rows.append([a.k.x/FREQ,a.freq,a.group_velocity])
    z = abs(np.array(fields).conj()@ref.transpose(0,2,1))
    admitted = []
    for i,(n,f,g) in enumerate(rows):
        match = z[:,i,2]
        margin = match-np.maximum(z[:,1-i,2],z[:,i,:2].max(axis=1))
        if min(match)>=.95 and min(margin)>=.05 and g>0 and n>np.sqrt(CLAD) and abs(f/FREQ-1)<=1e-5:
            admitted.append(i+1)
        rows[i].extend([min(match),min(margin)])
    if admitted!=[1]:
        raise ValueError(("Identity",rows))
    return rows


def read(s,old,r,a,b):
    m = s.m
    i,j = s.R.index(r),s.PAIRS.index((a,b))
    root = wire.ROOT/f"r{r}"/s.tag(a,b)
    stamp = root/"solid.json"
    solid = m.read(stamp)
    p = root/"aperture-5.npz"
    if (old["launch"]["box"][4*i+j]["id"]!=m.sha(stamp) or solid["receipt"]!=m.sha(root/"receipt.json")
        or solid["fields"]!=m.sha(root/"box.dat") or m.read(root/"receipt.json")["artifacts"][p.name]!=m.sha(p)):
        raise ValueError("Field identity")
    with np.load(p) as d,np.load(root/"box.dat") as box:
        np.testing.assert_array_equal(d["x_um"][[0,-1]],X)
        u = {k:d[k] for k in ("weights","y","native_alpha","native_net_flux","native_k_cycles_per_um",
                              "incident_flux_E","incident_flux_H")}
        u.update(planes=[d["fields"][:,[0,-1]],box["waves"]],net=box["flux"][:,:2])
    if a==b:
        pairs = []
        for k,digest in enumerate(old["modal"]["scans"][i]["straight"][j]["ids"]):
            p = root/f"face-{k}.npz"
            if m.sha(p.with_suffix(".json"))!=digest or m.sha(p)!=m.read(p.with_suffix(".json"))["data"]:
                raise ValueError("Face identity")
            with np.load(p) as d:
                pairs.append([np.array([[d[f"{i}-{t}-{c}"] for c in range(4)] for t in (-1,1)]) for i in (0,1)])
        u["pairs"] = pairs
    return u

def solve(mp,s,row,d,target):
    from measure_vector_step_meep import FREQ
    r,w = row["mesh"],row["width"]
    values,expected,report,_ = wire.static(mp,s,row,False)
    sim,observe = wire.setup(mp,r,values,(w,w))
    auto,one = flux(mp,sim,0),flux(mp,sim,1)
    try:
        actual,check = observe()
        if report!=actual or not wire.f.model.passed(wire.f.model.audit(mp,sim,r,w/1000,w/1000,X)):
            raise ValueError("Control")
        for a,b in zip(expected,check,strict=True):
            np.testing.assert_array_equal(a,b)
        sim._evaluate_dft_objects()
        stride = [p.E.get_decimation_factor() for p in auto+one]
        if stride!=[p.H.get_decimation_factor() for p in auto+one] or stride[2:]!=[1,1]:
            raise ValueError("Stride")

        def load(p,data):
            stored = sim.get_flux_data(p)
            for a,b in zip(stored,data,strict=True):
                if a.shape!=b.shape or a.dtype!=b.dtype or not np.isfinite(b).all():
                    raise ValueError("Buffer")
                a[:] = b
            sim.load_flux_data(p,stored)
            return mp.get_fluxes(p)[0]

        def coef(p,h,tol=1e-10):
            q = sim.get_eigenmode_coefficients(p,[1],eig_resolution=h,
                            eig_parity=mp.EVEN_Y+mp.EVEN_Z,eig_tolerance=tol)
            return abs(q.alpha[0,0,0])**2,q.kpoints[0].x

        powers = abs(d["native_alpha"][:,:,0])**2
        diff = []
        for i in (0,1):
            net = load(auto[0],[d[k][i] for k in ("incident_flux_E","incident_flux_H")])
            P,k = coef(auto[0],2*r)
            diff.append([net/d["native_net_flux"][i,0]-1,P/powers[i,0]-1,k/d["native_k_cycles_per_um"][i,0]-1])
        if not np.max(np.abs(diff))<=1e-6:
            raise ValueError(("Control replay",diff))
        result = []
        for h in (target,):
            rows = mode(mp,s,sim,h,w)
            def project(tol):
                a = np.zeros((2,2,3))
                for i in (0,1):
                    for j,p in enumerate(one):
                        net = load(p,pack(mp,p,X[j],r,d["pairs"][i][j]))
                        P,k = coef(p,h,tol)
                        a[i,j] = P,net/d["net"][i,j]-1,k/(rows[0][0]*FREQ)-1
                z = np.abs(a[:,:,1:]).max(axis=(0,1))
                if not (z[0]<=1e-8 and a[:,:,0].min()>0):
                    raise ValueError(("Coefficient replay",a))
                print(r,w,h,tol,z,flush=True)
                return dict(p=a[:,:,0].tolist(),errors=z.tolist(),ok=bool(z[1]<=1e-5))
            v = project(1e-10)
            if not v["ok"]:
                v = dict(**project(1e-12),initial=v)
            result.append(dict(rows=rows,**v))
    finally:
        sim.reset_meep()
    return dict(stride=stride,replay=diff,one=result)


def readings(m,data,i,j):
    from check_third_meep_source import external
    from analyze_third_meep_straight import anchored_basis
    from compare_vector_step_meep import project
    x,y,z = data[i],data[1-i],data[i+2]
    w = x["weights"]
    for q in (y,z):
        np.testing.assert_array_equal(w,q["weights"])
        np.testing.assert_array_equal(x["y"],q["y"])
    def basis(q,k):
        return anchored_basis(q["planes"][j],w,external(m.EME,(.5,.46)[k],q["y"])[2])[0]
    a,b = basis(x,i),basis(y,1-i)
    u,v,d = (q["planes"][j] for q in (x,y,z))
    inc = project(u[:,0],a,w)[:,0]
    out = project(v[:,1],b,w)[:,0]
    r = project(d[:,0]-u[:,0],a,w)[:,1]/inc
    t = project(d[:,1],b,w)[:,0]/inc
    return np.array([r,t,abs(t*inc/out)**2])


def metrics(waves,T):
    """Dimensions of waves are mesh, direction, r/t/factor and epoch."""
    a,b = waves[:,:,:2,:].transpose(2,0,1,3)
    r,s = a[:,:,-1]
    x,y = b[:,:,-1]
    t,u = T[:,:,-1]
    q = np.stack([abs(s-r),abs(s)/abs(r)-1,u-t,np.angle(y/x)],axis=1)
    late = abs(waves[:,:,:2,1]-waves[:,:,:2,0]).max()
    passed = np.all(abs(q)<=[.001,.25,.005,.08]) and late<=.005
    return dict(delta=q.tolist(),late=late,ok=bool(passed))


def review(s,old,rows):
    meshes,auto = [],[]
    for k,r in enumerate(s.R):
        data = [read(s,old,r,*p) for p in s.PAIRS]
        meshes.append([[readings(s.m,data,i,j) for i in (0,1)] for j in (0,1)])
        auto.extend([abs(d["native_alpha"][:,:,0])**2 for d in data[:2]])
    waves = np.array(meshes).transpose(1,0,2,3,4)
    results,factors = [[],[]],[]
    for case in ("auto","matched",0,1):
        if case=="auto":
            p = auto
        else:
            q = [d["one"][i//2 if case=="matched" else case] for i,d in enumerate(rows)]
            if not all(t and t["ok"] for t in q):
                factors.append(None)
                for line in results:
                    line.append(None)
                continue
            p = [t["p"] for t in q]
        a = np.array(p).reshape(2,2,2,2)
        scale = a[:,::-1,:,1]/a[:,:,:,0]
        factors.append(scale.tolist())
        for j,t in enumerate(waves):
            T = t[:,:,2,:].real*scale
            if case=="auto" and j==0:
                for k,group in enumerate(old["launch"]["drives"]):
                    for i,z in enumerate(group):
                        y = [complex(*z[k]) for k in ("Meep_r","Meep_t")]+[z["calibrated_modal_T"]]
                        np.testing.assert_allclose([*t[k,i,:2,1],T[k,i,1]],y,atol=1e-12,rtol=0)
            results[j].append(metrics(t,T))
    return dict(real=waves.real.tolist(),imag=waves.imag.tolist(),factors=factors,checks=results)

def study(mp,s,cmd,args):
    from scripts.review_weaksolid30 import archive
    m = s.m
    p = m.DOC/"receiver-weak01.json"
    if m.sha(p)!=PLAN or any(m.sha(k)!=v for k,v in m.read(p)["pins"].items()):
        raise ValueError("Protocol")
    if m.sha(m.DOC/"tolerance-weak01.json")!=RULE:
        raise ValueError("Rule")
    path = m.DOC/"isolate-weak01.json"
    if m.sha(path)!=ISOLATED:
        raise ValueError("Failure provenance")
    issue = m.read(path)
    key = dict(plan=PLAN,worker=m.sha(__file__),rule=RULE,isolate=ISOLATED)
    old = json.loads(gzip.decompress((m.DOC/"sheet-weak01.json.gz").read_bytes()))
    ROOT.mkdir(exist_ok=True)
    marker = ROOT/"pilot.json"
    if cmd=="pilot":
        d = dict(key=key,errors=[pilot(mp,r) for r in (8,16)])
        print(d)
        if not marker.exists():
            m.save(marker,d)
        if m.read(marker)!=d:
            raise ValueError("Repeat")
        return
    test = m.read(marker)
    if test["key"]!=key or not np.max(test["errors"])<=1e-8:
        raise ValueError("Pilot")
    rows = wire.protocol(s)["rows"]

    def one(row,new,h):
        r,w = row["mesh"],row["width"]
        if h not in (64,80) or (h==80 and r==32):
            raise ValueError("Arm")
        path = ROOT/f"{r}-{w}-{h}.json"
        info = dict(key=key,r=r,w=w,h=h)
        if new:
            data = solve(mp,s,row,read(s,old,r,w,w),h)
            print(data)
            if not path.exists():
                m.save(path,dict(info=info,data=data))
            if data!=m.read(path)["data"]:
                raise ValueError("Repeat")
        d = m.read(path)
        if d["info"]!=info:
            raise ValueError("Identity")
        return d["data"]

    if cmd=="solve":
        r,w,h = map(int,args)
        one(next(t for t in rows if (t["mesh"],t["width"])==(r,w)),True,h)
    elif cmd=="review":
        def past(k,name):
            p = ROOT.parent/name
            if m.sha(p)!=issue[k]:
                raise ValueError("Failed trial provenance")
            return p
        past("time","receiver-32-460-repeat.time")
        past("log","receiver-32-460-repeat.log")
        trial = m.read(past("record","receiver-repeat/32-500.json"))
        if trial["info"]["key"]["worker"]!=issue["source"]:
            raise ValueError("Prior control")
        values = []
        for i,row in enumerate(rows):
            a = one(row,False,64)
            if i==0 and a!=dict(trial["data"],one=trial["data"]["one"][:1]):
                raise ValueError("Isolated repeat")
            if i<2:
                b = trial["data"]["one"][1] if i==0 else None
            else:
                z = one(row,False,80)
                if a["stride"]!=z["stride"] or a["replay"]!=z["replay"]:
                    raise ValueError("Automatic replay")
                b = z["one"][0]
            values.append(dict(a,one=[a["one"][0],b]))
        result = review(s,old,values)
        print(result["checks"])
        archive(dict(**test,rows=values,**result),m.DOC/"receiver-weak01.json.gz")
    else:
        raise ValueError("Command")


if __name__=="__main__":
    with wire.f.model.session() as (mp,s,_,_):
        study(mp,s,sys.argv[1],sys.argv[2:])
