"""Separate matched analytic experiment. The model in every stage is geometry() below."""
import os
import sys
from unittest.mock import patch

import numpy as np

from scripts import balance_weak30 as b
from scripts import review_weakgrid30 as q
from scripts.balance_weak30 import m,d
from scripts.decimate_weak30 import z

ROOT=m.ROOT/"solid"
PLAN=m.DOC/"vector-eme-weaksolid30-plan.json"
MASK=ROOT/"masks.json"
R=(32,40)
W=(500,460)
PAIRS=((500,500),(460,460),(500,460),(460,500))


def key():
    pins=(z.__file__,q.__file__,b.__file__,m.DOC/"vector-eme-weakmesh30.json.gz")
    if list(map(m.sha,pins))!=m.read(PLAN)["pins"]:
        raise ValueError("Changed baseline")
    return dict(parent=z.identity(),worker=m.sha(__file__),plan=m.sha(PLAN),model="native overlapping blocks")


def geometry(_,widths):
    import meep as mp
    from measure_vector_step_meep import CORE
    si=mp.Medium(epsilon=CORE)
    a,c=widths
    blocks=[mp.Block(size=mp.Vector3(mp.inf,min(widths),.22),material=si)]
    if a!=c:
        blocks.append(mp.Block(size=mp.Vector3(3,max(widths),.22),
            center=mp.Vector3(-1.5 if a>c else 1.5),material=si))
    return dict(geometry=blocks,subpixel_tol=1e-5,subpixel_maxeval=10000)


def stage(r):
    return ROOT/f"r{r}"


def tag(a,c):
    return f"THIRD-{a}-{c}"


def frame(r,a,c):
    import meep as mp
    from measure_open_vector_step_meep import faithful_stack
    from measure_vector_step_meep import CLAD
    s=mp.Simulation(cell_size=mp.Vector3(6,6,6),resolution=r,Courant=.5,k_point=mp.Vector3(),
        default_material=mp.Medium(epsilon=CLAD),symmetries=[mp.Mirror(mp.Y),mp.Mirror(mp.Z)],
        eps_averaging=True,boundary_layers=[mp.PML(h,direction=j) for h,j in zip((.625,.5,.5),(mp.X,mp.Y,mp.Z))],
        **geometry(None,(a/1000,c/1000)))
    s.init_sim()
    eps,x,y,t,_=faithful_stack(s)
    s.reset_meep()
    return dict(epsilon=eps,x=x,y=y,z=t)


def masks(acquire=False):
    ids={}
    checks=[]
    for r in R:
        box=stage(r)
        if acquire:
            box.mkdir(parents=True,exist_ok=True)
        maps={}
        for a,c in PAIRS:
            p=box/(tag(a,c)+".npz")
            if acquire and not p.exists():
                with p.open("xb") as f:
                    np.savez_compressed(f,**frame(r,a,c))
            ids[str(p)]=m.sha(p)
            with np.load(p) as f:
                u=f["epsilon"]
                maps[a,c]=u
                if a!=c:
                    col=[]
                    for j,x in enumerate(f["x"]):
                        w=a if x<0 else c
                        t=abs(u[j]-maps[w,w][j])
                        col.append((t if x else t[abs(f["y"])<=.14]).max())
                    checks.append(col)
                    print(r,a,c,col)
    out=dict(key=key(),maps=ids,check=checks,passed=bool(np.max(checks)<=1e-6))
    if acquire and not MASK.exists():
        m.save(MASK,out)
    if m.read(MASK)!=out or not out["passed"]:
        raise ValueError("Terminal masks")


def source(r,w,new=False):
    import probe_weak_source_dispersion as p
    box=stage(r)/"probes"
    base=box/f"w{w}-r{r}-span6.0"
    snap=base/"solid.json"
    if not new and not snap.exists():
        raise FileNotFoundError(snap)
    with patch.object(p,"representation",geometry):
        p.run(box,[m.EME,z.REF],r,6.,w)
    original=base/"receipt.json"
    row=dict(key=key(),masks=m.sha(MASK),probe=m.sha(original))
    if new and not snap.exists():
        m.save(snap,row)
    if m.read(snap)!=row:
        raise ValueError("Source")
    return m.sha(snap),z.admitted(original)==[1]


def admit(new=False):
    masks()
    pairs=[source(r,w) for r in R for w in W]
    good=all(v for _,v in pairs)
    for r in R:
        p=stage(r)/"admit.json"
        out=dict(key=key(),profiles=[list(i) for i in pairs],eligible_bilateral_settings=(
            [dict(mesh=r,span_um=6.)] if good else []))
        if new and not p.exists():
            m.save(p,out)
        if m.read(p)!=out:
            raise ValueError("Admission")
    if not good:
        raise ValueError("Band gates")


def purity(r,w):
    from analyze_third_meep_straight import analyze
    root=stage(r)
    out=analyze(root,root/"probes",m.EME,z.REF,w,refined=True)
    p=root/f"vector-eme-third-meep-straight-{w}-r{r}.json"
    if not p.exists():
        m.save(p,out)
    if m.read(p)!=out or not out["physical_purity_gate"]:
        raise ValueError("Purity")
    return m.sha(p)


def drive(r,a,c,mode="new"):
    import meep as mp
    import measure_third_meep_step as s
    from measure_vector_step_meep import FREQ
    root=stage(r)
    job=tag(a,c)
    target=root/job
    restart=root/(job+"-state")
    stamp=target/"solid.json"
    k=dict(key=key(),r=r,ports=[a,c],admission=m.sha(root/"admit.json"))
    if a!=c:
        k["straight"]=[purity(r,w) for w in W]
    if mode!="verify":
        if (target/"receipt.json").exists():
            raise FileExistsError(target)
        restart.mkdir(exist_ok=mode=="resume")
        fields,flux,waves,net=[],[],[],[]
        cs=[mp.Ey,mp.Ez,mp.Hy,mp.Hz]
        class Run(mp.Simulation):
            def init_sim(self,*args,**kw):
                if not fields:
                    for x in (-1.25,1.25):
                        pos,size=mp.Vector3(x),mp.Vector3(0,5,5)
                        fields.append(self.add_dft_fields(cs,[FREQ],center=pos,size=size,decimation_factor=1))
                        region=mp.FluxRegion(center=pos,size=size,direction=mp.X)
                        flux.append(self.add_flux(FREQ,0,1,region,decimation_factor=1))
                    flux.extend(b.faces(self))
                return super().init_sim(*args,**kw)

            def run(self,**kw):
                if "until_after_sources" in kw:
                    if mode=="resume":
                        m.restore(mp,self,restart,k)
                    start=self.timestep()
                    def tick(v):
                        if v.timestep()>start and v.timestep()%1024==0:
                            m.checkpoint(v,restart,k)
                    super().run(tick,**kw)
                else:
                    super().run(**kw)
                if any(o.E.get_decimation_factor()!=1 or o.H.get_decimation_factor()!=1 for o in flux):
                    raise ValueError("Flux stride")
                waves.append([[self.get_dft_array(f,j,0).squeeze() for j in cs] for f in fields])
                net.append([mp.get_fluxes(f)[0] for f in flux])
                print(job,self.timestep(),net[-1])

        with patch.object(mp,"Simulation",Run),patch.object(s,"representation",geometry):
            s.acquire(root,root/"probes",(a,c),mesh=r,refined=True)
        with (target/"box.dat").open("xb") as f:
            np.savez(f,waves=waves,flux=net)
        m.save(stamp,dict(key=k,receipt=m.sha(target/"receipt.json"),fields=m.sha(target/"box.dat")))
    if m.read(stamp)!=dict(key=k,receipt=m.sha(target/"receipt.json"),fields=m.sha(target/"box.dat")):
        raise ValueError("Changed run")
    if s.verified(target)["actual_steps"]!={32:6197,40:7746}[r]:
        raise ValueError("Clock")
    with np.load(target/"epsilon.npz") as f,np.load(root/(job+".npz")) as v:
        for name in ("x","y","z","epsilon"):
            np.testing.assert_allclose(f[name],v[name],atol=1e-6,rtol=0)
    if a==c:
        purity(r,a)
    with np.load(target/"box.dat") as f,np.load(target/"aperture-5.npz") as g:
        p=d.power(f["waves"],g["weights"])
        z0=f["flux"]
    x=z0/z0[:,:1]
    x[:,0]=-1
    e=max(abs(x[:,1]-p[:,1]/p[:,0]))
    diff=np.max(abs(x[:,2::2]-x[:,3::2]))
    closure=x.sum(axis=1)
    ok=e<=.0002 and diff<=1e-8 and max(abs(closure))<=.0002
    return dict(id=m.sha(stamp),sum=closure.tolist(),mirror=diff,field=e,passed=bool(ok))


def main(args):
    import meep as mp
    if (len(os.sched_getaffinity(0))!=1 or os.getenv("CUDA_VISIBLE_DEVICES")!="" or mp.count_processors()!=1
        or m.sha(mp._meep.__file__)!=m.read(m.PLAN)["native"] or mp.is_single_precision()):
        raise ValueError("Require CPU")
    mp.verbosity(0)
    if args==["maps"]:
        masks(True)
    elif args[0]=="source":
        masks()
        for r in R:
            source(r,int(args[1]),True)
    elif args==["admit"]:
        admit(True)
    else:
        admit()
        r,a,c=map(int,args[:3])
        if r not in R or (a,c) not in PAIRS:
            raise ValueError(args)
        print(drive(r,a,c,*args[3:]))


if __name__=="__main__":
    main(sys.argv[1:])
