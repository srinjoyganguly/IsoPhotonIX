"""Blind wider-source application to the second guide and the abrupt step."""
import gzip
import json
import sys
from time import perf_counter

import numpy as np

from scripts import wall_weak01 as wall
from scripts.wall_weak01 import f,modal,wire

PLAN = "71ab185f9b01368d05fb522730d270f0ebc52032825f121f1187d9fd3bb97eb4"
ROOT = wall.ROOT.parent/"span"
W = (500,460)


def profile(mp,s,r,row):
    w = row["width"]
    base = modal.profile(s,r,w,row["large"])
    beta = row["large"]["n"]*wire.g.K
    c = np.cos(beta/(2*r))
    with np.load(s.stage(r)/f"phase-{w}-10.npz") as d:
        ey,ez = np.split(d["E"],3)[1:]
        hz,hy = np.split(d["H"],2)

    def reflect(a,transpose=False):
        i,j = np.arange(7*r+2)-(7*r+1)/2,np.arange(7*r+1)-7*r/2
        q = a.reshape(5*r,-1)
        if transpose:
            q = q.T
        v = q[np.ix_(abs(i).astype(int),abs(j).astype(int))]*np.sign(i)[:,None]
        return v.T if transpose else v
    fields = [reflect(ey),reflect(ez,True),-c*reflect(hy,True),c*reflect(hz)]
    mid = fields[0][r:-r,r:-r]
    scale = np.vdot(mid,base[0])/np.vdot(mid,mid)
    x = [scale*v for v in fields]
    for a,b in zip(base,x):
        np.testing.assert_allclose(a,b[r:-r,r:-r],atol=1e-10,rtol=0)
    # Match the original summation order on the two transposed components.
    wide = [np.ascontiguousarray(a/np.sqrt(modal.cross(x,x).real)) for a in x]
    modal.check(wide)
    current = wire.pilot.sheets(*x[:2],x[2]/c,x[3]/c,np.exp(-.5j*beta/r))
    if w==460:
        p,q = wall.extent(s,r,row)
        for a,b in zip(wide+list(current),p[7]+list(q),strict=True):
            np.testing.assert_array_equal(a,b)
    _,expected,_,digest = wire.static(mp,s,row,False)
    return {5:base,7:wide},current,expected,digest


def acquire(mp,s,folder,key,source,cmd):
    from measure_open_vector_step_meep import faithful_stack
    m,r = s.m,key["r"]
    a,b = key["ports"]
    start = perf_counter()
    sim,extra,ops,cs,pos = wall.setup(mp,r,7,source[1])
    # Set the registered port widths before the geometry is discretised.
    widths = (a/1000,b/1000)
    sim.geometry = f.model.geometry(mp,r,widths)["geometry"]
    errors = []
    try:
        sim.init_sim()
        grid = [sim.fields.user_volume.num_direction(i) for i in (mp.X,mp.Y,mp.Z)]
        if grid!=[6*r,8*r,8*r] or abs(sim.fields.dt-.5/r)>1e-14:
            raise ValueError("Domain")
        with np.load(s.stage(r)/(s.tag(a,b)+".npz")) as old:
            for k,v in zip(("epsilon","x","y","z"),faithful_stack(sim)):
                np.testing.assert_allclose(v,old[k],atol=1e-6,rtol=0)
        if not f.model.passed(f.model.audit(mp,sim,r,*widths,[wire.X,-1.25,-1,0,1,1.25])):
            raise ValueError("Tensor")
        for c,x,v,op in zip(cs,pos,source[2],ops,strict=True):
            op.control()
            p = op.seen
            if not p[p.shape[0]//2+1:-2,p.shape[1]//2+1:-2].all():
                raise ValueError("Source")
            q = sim.get_source(c,center=x,size=mp.Vector3(0,5,5))
            errors.append(np.linalg.norm((q-v)[2:-2,2:-2])/np.linalg.norm(v[2:-2,2:-2]))
        if not np.max(errors)<=1e-10:
            raise ValueError("Readback")
        if cmd=="static":
            return print(grid,errors)
        restart = folder/"restart"
        restart.mkdir(parents=True,exist_ok=cmd=="resume")
        if cmd=="resume":
            m.restore(mp,sim,restart,key)
        begin = sim.timestep()

        def tick(v):
            if v.timestep()>begin and v.timestep()%1024==0:
                m.checkpoint(v,restart,key)

        sim.run(tick,until_after_sources=35)
        f.snapshot(m,sim,extra,folder,key,0)
        print("Window",sim.timestep(),flush=True)
        sim.run(until=30)
        f.snapshot(m,sim,extra,folder,key,1)
    finally:
        sim.reset_meep()
    m.save(folder/"complete.json",dict(key=key,readback=errors,grid=grid,seconds=perf_counter()-start,
                                       ids=[m.sha(folder/f"face-{i}.json") for i in (0,1)]))

def read(m,r,path,key,bases,ports):
    marker = path/"complete.json"
    d = m.read(marker)
    if d["key"]!=key:
        raise ValueError("Acquisition")
    scans,z = {5:[],7:[]},[]
    for i,step in enumerate({32:(4277,6197),40:(5346,7746)}[r]):
        p = path/f"face-{i}.json"
        raw = p.with_suffix(".npz")
        if d["ids"][i]!=m.sha(p) or m.read(p)!=dict(key=key,step=step,data=m.sha(raw)):
            raise ValueError("Window")
        with np.load(raw) as data:
            def fields(j,t=0):
                return [data[f"{j}-{t}-{c}"] for c in range(4)]
            net = np.array([sign*f.staggered(fields(j),(5*r//2,5*r,5*r),j//2,r)
                            for j,sign in enumerate(f.SIGNS)])
            if not net[0]<0:
                raise ValueError("Forward input")
            z.append(net/(-net[0]))
            for L in scans:
                row = []
                for j,w in enumerate(ports):
                    h = fields(j,0 if L==5 else 7)
                    a = modal.split([v*(L/5) for v in h],bases[w][0][L])
                    np.testing.assert_allclose(a[2],f.staggered(h,(5*r//2,L*r,L*r),0,r),rtol=1e-12,atol=0)
                    row.append(a)
                scans[L].append(row)
    z = np.array(z)
    ok = max(abs(z.sum(axis=1)))<=.0002 and abs(z[:,2::2]-z[:,3::2]).max()<=1e-8
    rec = dict(id=m.sha(marker),seconds=d["seconds"],source=max(d["readback"]),signed=z.tolist(),closed=bool(ok))
    return rec,{k:np.array(v) for k,v in scans.items()}


def compare(x,y,mesh):
    (r,t),(s,u) = x,y
    errors = [abs(u)**2-abs(t)**2,np.angle(u/t),abs(s-r),abs(abs(s)/abs(r)-1)]
    limits = [.005,.08,.001,.25] if mesh else [.02,.08,.01,.25]
    return dict(errors=errors,ok=bool(np.all(np.abs(errors)<=limits)))


def score(scans,ref):
    def project(scan,i,L):
        col = scan["step"][i]
        beta = [q["n"][-1]*wire.g.K for q in scan["straight"]]
        j = W.index(col["w"])
        z = [complex(*col[k][-1]) for k in ("r","t")]
        q = np.array(z)*np.exp(1j*(L-1.25)*np.array([2*beta[j],sum(beta)]))
        if len(scan["step"])==2:
            original = modal.face(dict(straight=scan["straight"],step=scan["step"][::-1]))
            np.testing.assert_allclose(q,original[int(L>0)][[j,1-j],j],atol=1e-12,rtol=0)
        return q
    rows = []
    for i,col in enumerate(scans[0]["step"]):
        j = W.index(col["w"])
        a,b = [project(q,i,0) for q in scans]
        d,e = [project(q,i,20) for q in scans]
        test = compare(a,b,True)
        refs = [compare(ref[[j,1-j],j],q,False) for q in (a,b)]
        delta = abs(e-d)
        late = all(q["step"][i]["late"] for q in scans)
        rows.append(dict(w=W[j],mesh=test,refs=refs,drift20=delta.tolist(),
                         local=late and test["ok"] and all(v["ok"] for v in refs)))
    return rows

def load(m,name):
    return json.loads(gzip.decompress((m.DOC/(name+".json.gz")).read_bytes()))


def study(mp,s,cmd,args):
    from scripts.review_weaksolid30 import archive
    m = s.m
    p = m.DOC/"span-weak01.json"
    if m.sha(p)!=PLAN or any(m.sha(k)!=v for k,v in m.read(p)["pins"].items()):
        raise ValueError("Protocol")
    cfg = wire.protocol(s)
    bases = {r:{} for r in s.R}
    indices = {}
    for t in cfg["rows"]:
        r,w = t["mesh"],t["width"]
        bases[r][w] = profile(mp,s,r,t)
        indices[r,w] = t["large"]["n"]
    if cmd=="static":
        for r in s.R:
            for a,b in s.PAIRS:
                if a!=460 or b!=460:
                    acquire(mp,s,None,dict(r=r,ports=[a,b]),bases[r][a],cmd)
        return

    prior = load(m,"wall-weak01")
    if (prior["worker"]!=m.sha(wall.__file__) or prior["plan"]!=wall.PLAN
        or prior["source"]!=m.sha(m.DOC/"sheet-weak01.json.gz")):
        raise ValueError("Lead control")
    for group in prior["runs"]:
        if not all(v["closed"] and all(t["guards"] for t in v["receivers"]) for v in group):
            raise ValueError("Acquisition guards")

    key = dict(plan=PLAN,worker=m.sha(__file__),wall=m.sha(m.DOC/"wall-weak01.json.gz"))
    def run(r,a,b,mode):
        path = ROOT/f"{r}-{a}-{b}"
        source = bases[r][a]
        info = dict(**key,r=r,ports=[a,b],current=source[3])
        if a==b==460:
            path = wall.ROOT/f"{r}-7"
            if m.sha(path/"complete.json")!=prior["runs"][s.R.index(r)][1]["id"]:
                raise ValueError("Parent")
            info = m.read(path/"complete.json")["key"]
        elif mode!="verify":
            if (path/"complete.json").exists():
                raise FileExistsError(path)
            acquire(mp,s,path,info,source,mode)
        return read(m,r,path,info,bases[r],(a,b))

    def straight(r,w,mode):
        rec,scan = run(r,w,w,mode)
        tests = [wall.measure(scan[k],indices[r,w]) for k in (5,7)]
        if w==460 and tests!=prior["runs"][s.R.index(r)][1]["receivers"]:
            raise ValueError("Replay")
        ok = rec["closed"] and tests[1]["guards"] and max(abs(e) for e in tests[1]["error"])<=8e-5
        return rec,scan,tests,bool(ok)

    leads = {(r,460):straight(r,460,"verify") for r in s.R}
    if not all(q[-1] for q in leads.values()):
        raise ValueError("460 nm index or guard")
    if cmd in ("new","verify","resume"):
        r,a,b = map(int,args)
        if r not in s.R or (a,b) not in ((500,500),(460,500),(500,460)):
            raise ValueError("Coordinates")
        if a==b:
            rec,_,tests,ok = straight(r,a,cmd)
            print(rec,tests,ok)
            return
        if not all(straight(t,500,"verify")[-1] for t in s.R):
            raise ValueError("500 nm index or guard")
        if a==500:
            for t in s.R:
                run(t,460,500,"verify")
        rec,scan = run(r,a,b,cmd)
        print(rec,modal.step(a,scan[7],straight(r,a,"verify")[1][7],[]))
        return
    n = {"leads":0,"primary":1,"review":2}[cmd]
    leads.update({(r,500):straight(r,500,"verify") for r in s.R})
    passed = all(t[-1] for t in leads.values())
    if n and not passed:
        raise ValueError("Gates")
    real,imag = load(m,"vector-eme-weakgrid30")["levels"][-1]["face_common"]
    ref = np.array(real)+1j*np.array(imag)
    runs,view = [],[[],[]]
    for r in s.R:
        logs = [leads[r,w][0] for w in W]
        for k in (0,1):
            view[k].append(dict(straight=[leads[r,w][2][k] for w in W],step=[]))
        for a in (460,500)[:n]:
            rec,scan = run(r,a,960-a,"verify")
            logs.append(rec)
            for k,L in enumerate((5,7)):
                v = modal.step(a,scan[L],leads[r,a][1][L],[])
                del v["ids"]
                view[k][-1]["step"].append(v)
        runs.append(logs)
    checks = [score(t,ref) for t in view]
    ok = passed and all(t["closed"] for row in runs for t in row)
    local = [ok and v["local"] for v in checks[1]]
    complete = n==2 and all(local)
    far = complete and max(max(t["drift20"]) for t in checks[1])<=.02
    archive(dict(**key,runs=runs,scans=view,checks=checks,primary=local,bilateral=complete,
                 far=far,index=cfg["converged"],joint=far and cfg["converged"]),
            m.DOC/f"span-{cmd}-weak01.json.gz")


if __name__=="__main__":
    with f.model.session() as (mp,s,_,_):
        study(mp,s,sys.argv[1],sys.argv[2:])
