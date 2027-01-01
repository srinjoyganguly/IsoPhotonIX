"""Displace side absorbers and cross finite source and detector apertures."""
import gzip
import json
import sys
from time import perf_counter

import numpy as np
from scripts import sheet_weak01 as sheet
from scripts.sheet_weak01 import f,wire,modal

PLAN = "2a9baed7593fcce87392369e6ff98cb87912e7553041c5efe6b27cb5410b889b"
ROOT = wire.ROOT.parent/"wall"


def extent(s,r,row):
    base = modal.profile(s,r,460,row["large"])
    with np.load(s.stage(r)/"phase-460-10.npz") as d:
        ey,ez = np.split(d["E"],3)[1:]
        hz,hy = np.split(d["H"],2)
    t = np.arange(7*r+1)-3.5*r
    h = np.arange(7*r+2)-3.5*r-.5
    beta = wire.g.K*row["large"]["n"]
    c = np.cos(beta/(2*r))

    def view(a,j):
        y,z = (t,h) if j else (h,t)
        b = a.reshape(5*r,-1)[np.ix_(abs(y).astype(int),abs(z).astype(int))]
        return b*(np.sign(z) if j else np.sign(y)[:,None])

    v = [view(ey,0),view(ez,1),-c*view(hy,1),c*view(hz,0)]
    mid = v[0][r:-r,r:-r]
    scale = np.vdot(mid,base[0])/np.vdot(mid,mid)
    v = [a*scale for a in v]
    for a,b in zip(base,v):
        np.testing.assert_allclose(a,b[r:-r,r:-r],atol=1e-10,rtol=0)
    wide = [a/np.sqrt(modal.cross(v,v).real) for a in v]
    modal.check(wide)
    current = wire.pilot.sheets(*v[:2],v[2]/c,v[3]/c,np.exp(-.5j*beta/r))
    return {5:base,7:wide},current


def setup(mp,r,L,values):
    from measure_vector_step_meep import FREQ,CLAD
    ops = [wire.Sample(r,v) for v in values]
    cs = [mp.Ey,mp.Ez,mp.Hy,mp.Hz]
    pos = [mp.Vector3(wire.X-.5/r if j>=2 else wire.X) for j in range(4)]
    src = [mp.Source(mp.GaussianSource(FREQ,fwidth=.22,cutoff=3.5),component=c,
                     center=x,size=mp.Vector3(0,L,L),amp_func=a) for c,x,a in zip(cs,pos,ops)]
    sim = mp.Simulation(cell_size=mp.Vector3(6,8,8),resolution=r,Courant=.5,k_point=mp.Vector3(),
            default_material=mp.Medium(epsilon=CLAD),eps_averaging=True,sources=src,
            symmetries=[mp.Mirror(mp.Y),mp.Mirror(mp.Z)],
            boundary_layers=[mp.PML(h,direction=d) for h,d in zip((.625,.5,.5),(mp.X,mp.Y,mp.Z))],
            **f.model.geometry(mp,r,(.46,.46)))
    extra = list(f.monitors(mp,sim))
    for j,x in enumerate((-1.25,1.25)):
        obj = sim.add_dft_fields(cs,[FREQ],center=mp.Vector3(x),size=mp.Vector3(0,7,7),
                                 yee_grid=True,decimation_factor=1)
        extra.append((f"{j}-7",obj,cs))
    return sim,extra,ops,cs,pos


def acquire(mp,s,key,folder,values,expected,mode):
    from measure_open_vector_step_meep import faithful_stack
    m,r,L = s.m,key["r"],key["L"]
    restart = folder/"restart"
    restart.mkdir(parents=True,exist_ok=mode=="resume")
    start = perf_counter()
    sim,extra,ops,cs,pos = setup(mp,r,L,values)
    try:
        sim.init_sim()
        grid = [sim.fields.user_volume.num_direction(i) for i in (mp.X,mp.Y,mp.Z)]
        if grid!=[6*r,8*r,8*r] or abs(sim.fields.dt-.5/r)>1e-14:
            raise ValueError(("Cell",grid))
        with np.load(s.stage(r)/"THIRD-460-460.npz") as old:
            for k,v in zip(("epsilon","x","y","z"),faithful_stack(sim)):
                np.testing.assert_allclose(v,old[k],atol=1e-6,rtol=0)
        errors = []
        edge = slice(None) if L==5 else slice(2,-2)
        for c,x,v,op in zip(cs,pos,expected,ops,strict=True):
            op.control()
            if not op.seen[op.seen.shape[0]//2+1:-2,op.seen.shape[1]//2+1:-2].all():
                raise ValueError("Extended source")
            a = sim.get_source(c,center=x,size=mp.Vector3(0,5,5))
            b = v[edge,edge]
            errors.append(np.linalg.norm(a[edge,edge]-b)/np.linalg.norm(b))
        if not np.isfinite(errors).all() or max(errors)>1e-10:
            raise ValueError(("Currents",errors))
        if mode=="resume":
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

def measure(scans,predicted):
    u,v = np.array(scans).transpose(1,0,2)
    t = v[:,0]/u[:,0]
    n = (np.angle(t)+4*np.pi)/(2.5*wire.g.K)
    err = n-predicted
    power = abs(t)**2
    back = abs(u[:,1]/u[:,0])
    a = np.asarray(scans)
    fraction = 1-a[:,:,3].real/a[:,:,2].real
    drift = abs(t[1]-t[0])
    ok = (np.isfinite(a).all() and drift<=.005 and max(abs(power-1))<=.02 and max(back)<=.02 and fraction.min()>=.98
          and a[:,:,2].real.min()>0)
    return dict(n=n.tolist(),error=err.tolist(),power=power.tolist(),back=back.tolist(),drift=drift,
                fraction=fraction.tolist(),residual=a[:,:,3].real.tolist(),guards=bool(ok))


def run(mp,s,row,old,L,mode):
    m,r = s.m,row["mesh"]
    folder = ROOT/f"{r}-{L}"
    values,expected,_,current = wire.static(mp,s,row,False)
    key = dict(plan=PLAN,worker=m.sha(__file__),r=r,L=L,current=current,control=old)
    basis,wide = extent(s,r,row)
    for a,b in zip(values,wide):
        np.testing.assert_allclose(a,b[r:-r,r:-r],atol=1e-10,rtol=0)
    marker = folder/"complete.json"
    if mode!="verify" and not marker.exists():
        acquire(mp,s,key,folder,values if L==5 else wide,expected,mode)
    meta = m.read(marker)
    if meta["key"]!=key:
        raise ValueError("Run identity")
    scans = {5:[],7:[]}
    nets = []
    for i,step in enumerate({32:(4277,6197),40:(5346,7746)}[r]):
        stamp,raw = [folder/f"face-{i}.{k}" for k in ("json","npz")]
        if m.sha(stamp)!=meta["ids"][i] or m.read(stamp)!=dict(step=step,key=key,data=m.sha(raw)):
            raise ValueError("DFT epoch")
        with np.load(raw) as d:
            def get(j,t=0):
                return [d[f"{j}-{t}-{k}"] for k in range(4)]
            net = np.array([sign*f.staggered(get(j),(5*r//2,5*r,5*r),j//2,r)
                            for j,sign in enumerate(f.SIGNS)])
            if not net[0]<0:
                raise ValueError("Net input")
            nets.append(net/(-net[0]))
            for width in scans:
                line = []
                for j in (0,1):
                    fields = get(j,0 if width==5 else 7)
                    # modal.cross integrates a 5 µm square. Convert area on both factors.
                    split = modal.split([x*(width/5) for x in fields],basis[width])
                    test = f.staggered(fields,(5*r//2,width*r,width*r),0,r)
                    np.testing.assert_allclose(split[2],test,rtol=1e-12,atol=0)
                    line.append(split)
                scans[width].append(line)
    z = np.array(nets)
    ok = max(abs(z.sum(axis=1)))<=.0002 and abs(z[:,2::2]-z[:,3::2]).max()<=1e-8
    receivers = [measure(v,row["large"]["n"]) for v in scans.values()]
    return dict(id=m.sha(marker),grid=meta["grid"],seconds=meta["seconds"],source=max(meta["readback"]),
                signed=z.tolist(),closed=bool(ok),receivers=receivers)


def contrast(a,b,ok):
    x,y = [np.array(v["error"]) for v in (a,b)]
    success = ok and b["guards"] and max(abs(y))<=8e-5 and np.all(abs(y)<=.5*abs(x))
    return dict(delta=(y-x).tolist(),credit=bool(success))


def study(mp,s,mode,args):
    from scripts.review_weaksolid30 import archive
    m = s.m
    rule = m.DOC/"wall-weak01.json"
    settings = m.read(rule)
    source = m.DOC/"sheet-weak01.json.gz"
    d = json.loads(gzip.decompress(source.read_bytes()))
    if (m.sha(rule)!=PLAN or settings["wire"]!=m.sha(wire.__file__) or settings["sheet"]!=m.sha(sheet.__file__)
        or d["id"]["launcher"]!=settings["sheet"]):
        raise ValueError("Protocol")
    weak = {v["r"]:v["straight"][1] for v in d["modal"]["scans"]}
    if any(v["w"]!=460 or v["n_ok"] or not v["passed"] for v in weak.values()):
        raise ValueError("Trigger")
    table = {v["mesh"]:v for v in wire.protocol(s)["rows"] if v["width"]==460}

    def one(r,L,cmd):
        return run(mp,s,table[r],m.sha(source),L,cmd)

    if mode in ("new","resume","verify"):
        r,L = map(int,args)
        if r not in s.R or L not in (5,7):
            raise ValueError("Arm")
        print(one(r,L,mode))
        return
    if mode not in ("review","walls"):
        raise ValueError("Command")
    full = mode=="review"
    runs,tests = [],[]
    for r in s.R:
        a = one(r,5,"verify")
        b = one(r,7,"verify") if full else None
        runs.append([a,b])
        x,y = a["receivers"]
        gates = [contrast(weak[r],x,a["closed"]),contrast(x,y,a["closed"] and x["guards"])]
        if full:
            u,v = b["receivers"]
            gates.extend([contrast(x,u,a["closed"] and b["closed"] and x["guards"]),
                          contrast(weak[r],v,b["closed"])])
        tests.append(gates)
    archive(dict(plan=PLAN,worker=m.sha(__file__),source=m.sha(source),runs=runs,tests=tests,
                 credited=[all(k["credit"] for k in group) for group in zip(*tests)]),
            m.DOC/("wall-weak01.json.gz" if full else "wall-partial-weak01.json.gz"))


if __name__=="__main__":
    with f.model.session() as (mp,s,_,_):
        study(mp,s,sys.argv[1],sys.argv[2:])
