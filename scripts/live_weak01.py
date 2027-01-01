"""Check stride-one straight calibration with newly propagated Meep flux buffers."""
import gzip
import json
import sys

import numpy as np
from scripts import receiver_weak01 as z
from scripts.receiver_weak01 import wire

PLAN = "6dc10f393537aff6926d24ed3c5cf39c75e9d74123cf3f69bfeea8cf65651788"


def run(mp,s,cmd,row,target):
    from measure_vector_step_meep import FREQ
    from measure_open_vector_step_meep import faithful_stack
    m,r,w = s.m,row["mesh"],row["width"]
    path = z.ROOT.parent/"live"/f"{r}-{w}"
    stamp = path/"complete.json"
    state = path/"restart"
    x,y,report,current = wire.static(mp,s,row,False)
    key = dict(plan=PLAN,r=r,w=w,current=current,worker=m.sha(__file__))
    old = json.loads(gzip.decompress((m.DOC/"sheet-weak01.json.gz").read_bytes()))
    data = z.read(s,old,r,w,w)
    steps = {32:(4277,6197),40:(5346,7746)}[r]
    template = wire.ROOT/f"r{r}"/s.tag(w,w)
    cfg = m.read(template/"receipt.json")
    with np.load(template/"aperture-5.npz") as a:
        np.testing.assert_array_equal(a["times_um_c"],cfg["physical_meep_time_um_c"])
        np.testing.assert_array_equal(a["x_um"],[-1.25,-1.,1.,1.25])
    if cfg["configuration"]["source_x_um"]!=[wire.X,wire.X-.5/r] or cfg["actual_steps"]!=steps[-1]:
        raise ValueError("Launch")
    sim,observe = wire.setup(mp,r,x,(w,w))
    pair = z.flux(mp,sim,1)
    try:
        actual,fields = observe()
        grid = [sim.fields.user_volume.num_direction(i) for i in (mp.X,mp.Y,mp.Z)]
        if grid!=[6*r]*3 or abs(sim.fields.dt-.5/r)>1e-14:
            raise ValueError("Clock or domain")
        stack = faithful_stack(sim)
        with np.load(template/"epsilon.npz") as d:
            for k,v in zip(("epsilon","x","y","z"),stack):
                np.testing.assert_allclose(v,d[k],atol=1e-6,rtol=0)
        if cfg["bulk_epsilon"]!=stack[4] or cfg["artifacts"]["epsilon.npz"]!=m.sha(template/"epsilon.npz"):
            raise ValueError("Material")
        cuts = wire.f.model.audit(mp,sim,r,w/1000,w/1000,stack[1])
        if actual!=report or not wire.f.model.passed(cuts):
            raise ValueError("Source or material")
        for a,b in zip(y,fields,strict=True):
            np.testing.assert_array_equal(a,b)
        sim._evaluate_dft_objects()
        if any(p.get_decimation_factor()!=1 for p in m.chunks(sim)):
            raise ValueError("Stride")
        if cmd!="verify":
            if stamp.exists():
                raise FileExistsError(stamp)
            state.mkdir(parents=True,exist_ok=cmd=="resume")
            if cmd=="resume":
                m.restore(mp,sim,state,key)
            start = sim.timestep()

            def tick(v):
                if v.timestep()>start and v.timestep()%1024==0:
                    m.checkpoint(v,state,key)

            ids,times = [],[]
            for i,stop in enumerate(steps):
                if i:
                    sim.run(until=30)
                else:
                    sim.run(tick,until_after_sources=35)
                if sim.timestep()!=stop:
                    raise ValueError("Window")
                times.append(sim.meep_time())
                raw = {}
                for j,p in enumerate(pair):
                    raw[str(j)] = np.array(sim.get_flux_data(p))
                    q = sim.get_eigenmode_coefficients(p,[1],eig_resolution=2*r,
                        eig_tolerance=1e-10,eig_parity=mp.EVEN_Y+mp.EVEN_Z)
                    raw[f"a{j}"] = np.r_[q.alpha[0,0],mp.get_fluxes(p)[0],q.kpoints[0].x]
                file = path/f"{i}.npz"
                if file.exists():
                    with np.load(file) as d:
                        for k,v in raw.items():
                            np.testing.assert_array_equal(d[k],v)
                else:
                    np.savez(file,**raw)
                ids.append(m.sha(file))
            m.save(stamp,dict(key=key,ids=ids,times=times,cuts=cuts))
        rec = m.read(stamp)
        if rec["key"]!=key or rec["times"]!=cfg["physical_meep_time_um_c"] or rec["cuts"]!=cuts:
            raise ValueError("Identity")
        power,err = np.zeros((2,2)),[]
        for i in (0,1):
            file = path/f"{i}.npz"
            if rec["ids"][i]!=m.sha(file):
                raise ValueError("Raw")
            with np.load(file) as d:
                for j,p in enumerate(pair):
                    packed = z.pack(mp,p,z.X[j],r,data["pairs"][i][j])
                    diff = [np.linalg.norm(a-b)/np.linalg.norm(a) for a,b in zip(d[str(j)],packed,strict=True)]
                    plus,_,net,k = d[f"a{j}"]
                    power[i,j] = abs(plus)**2
                    err.append([*diff,abs(net/data["net"][i,j]-1),abs(power[i,j]/target["p"][i][j]-1),
                                abs(k/(target["rows"][0][0]*FREQ)-1)])
    finally:
        sim.reset_meep()
    e = np.max(err,axis=0)
    return dict(id=m.sha(stamp),p=power.tolist(),errors=e.tolist(),ok=bool(np.all(e<=[1e-8]*4+[1e-5])))


def study(mp,s,cmd,args):
    from scripts.review_weaksolid30 import archive
    m = s.m
    rule = m.DOC/"live-weak01.json"
    base = m.DOC/"receiver-weak01.json.gz"
    cfg = m.read(rule)
    if m.sha(rule)!=PLAN or cfg["receiver"]!=m.sha(base) or cfg["worker"]!=m.sha(z.__file__):
        raise ValueError("Parent")
    d = json.loads(gzip.decompress(base.read_bytes()))
    if not d["checks"][1][1]["ok"]:
        raise ValueError("No successful prediction")
    cfg = wire.protocol(s)
    logs = []
    for i,row in enumerate(cfg["rows"]):
        if cmd=="review" or args==[row["mesh"],row["width"]]:
            v = run(mp,s,"verify" if cmd=="review" else cmd,row,d["rows"][i]["one"][i//2])
            print(v,flush=True)
            logs.append(v)
    if cmd=="review":
        p = np.array([v["p"] for v in logs]).reshape(2,2,2,2)
        a = (np.array(d["real"])+1j*np.array(d["imag"]))[1]
        out = z.metrics(a,a[:,:,2,:].real*p[:,::-1,:,1]/p[:,:,:,0])
        change = np.array(out["delta"])[:,2]-np.array(d["checks"][1][1]["delta"])[:,2]
        ok = all(v["ok"] for v in logs) and out["ok"] and max(abs(change))<=1e-8
        archive(dict(plan=PLAN,worker=m.sha(__file__),rows=logs,measurement=out,
                     difference=change.tolist(),passed=bool(ok)),m.DOC/"live-weak01.json.gz")
    elif len(logs)!=1:
        raise ValueError("Case")


if __name__=="__main__":
    with wire.f.model.session() as (mp,s,_,_):
        cmd = sys.argv[1]
        if cmd not in ("new","verify","resume","review"):
            raise ValueError("Command")
        study(mp,s,cmd,list(map(int,sys.argv[2:])))
