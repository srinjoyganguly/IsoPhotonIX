"""Material controls on the same nominal 500 nm guide and launch command."""
import gzip
import json
import os
import sys

import numpy as np

from scripts import balance_weak30 as b
from scripts.balance_weak30 import d,m

PLAN=m.DOC/"vector-eme-weakmask30-plan.json"
SOURCE=m.DOC/"vector-eme-weakwall30.json.gz"
CASES=("callback","block","off")


def bind(case):
    r=m.read(PLAN)
    if case not in CASES or r["driver"]!=m.sha(b.__file__) or r["ref"]!=m.sha(SOURCE):
        raise ValueError("Baseline")
    return m.ROOT/f"mask-{case}",dict(case=case,plan=m.sha(PLAN),worker=m.sha(__file__),base=b.bind(40)[2])


def drive(case,resume):
    import meep as mp
    from measure_continuous_step import representation
    from measure_open_vector_step_meep import faithful_stack
    from measure_vector_step_meep import CLAD,CORE,FREQ
    root,key=bind(case)
    if (len(os.sched_getaffinity(0))!=1 or os.getenv("CUDA_VISIBLE_DEVICES")!="" or mp.count_processors()!=1
        or m.sha(mp._meep.__file__)!=m.read(m.PLAN)["native"] or mp.is_single_precision()):
        raise ValueError("CPU")
    mp.verbosity(0)
    root.mkdir(exist_ok=resume)
    v=mp.Vector3
    mask=representation("binary-function",(.5,.5))
    if case=="block":
        mask["geometry"]=[mp.Block(size=v(mp.inf,.5,.22),material=mp.Medium(epsilon=CORE))]
    if case=="off":
        mask["geometry"][0].material.do_averaging=False
    source=mp.EigenModeSource(src=mp.GaussianSource(FREQ,fwidth=.22,cutoff=3.5),center=v(-1.875),size=v(0,5,5),
        direction=mp.X,eig_band=1,eig_parity=mp.EVEN_Y+mp.EVEN_Z,eig_match_freq=True,eig_resolution=80)
    s=mp.Simulation(cell_size=v(6,6,6),resolution=40,Courant=.5,k_point=v(),default_material=mp.Medium(epsilon=CLAD),
        sources=[source],eps_averaging=case!="off",symmetries=[mp.Mirror(mp.Y),mp.Mirror(mp.Z)],
        boundary_layers=[mp.PML(h,direction=i) for h,i in zip((.625,.5,.5),(mp.X,mp.Y,mp.Z))],**mask)
    cs=[mp.Ey,mp.Ez,mp.Hy,mp.Hz]
    planes=(-1.25,1.25)
    fields=[s.add_dft_fields(cs,[FREQ],center=v(x),size=v(0,5,5),decimation_factor=1) for x in planes]
    faces=[s.add_flux(FREQ,0,1,mp.FluxRegion(center=v(x),size=v(0,5,5),direction=mp.X),decimation_factor=1)
           for x in planes]+list(b.faces(s))
    s.init_sim()
    eps=faithful_stack(s)[0]
    _,y,z,w=s.get_array_metadata(dft_cell=fields[0])
    h=[]
    p=root/"history.npy"
    if resume:
        row=m.read(root/"history.json")
        m.restore(mp,s,root,key)
        if row["sha"]!=m.sha(p):
            raise ValueError("History")
        h=list(np.load(p))
    def tick(sim):
        n=sim.timestep()
        if n==len(h):
            return
        if n!=len(h)+1:
            raise ValueError("Clock")
        h.append([[sum(sim.get_field_point(c,v(x+a,.1875,.0625)) for a in (-.0125,.0125))/2
                   for c in cs] for x in planes])
        if n<=5120 and not n%1024:
            np.save(p,h)
            m.checkpoint(sim,root,key)
            tmp=root/"new.json"
            m.save(tmp,dict(sha=m.sha(p)))
            tmp.replace(root/"history.json")
    flux=[]
    waves=[]
    for k,n in zip((dict(until_after_sources=35),dict(until=30)),(5346,7746)):
        s.run(tick,**k)
        tick(s)
        if len(h)!=n:
            raise ValueError("Window")
        flux.append([mp.get_fluxes(f)[0] for f in faces])
        waves.append([[s.get_dft_array(a,c,0).squeeze() for c in cs] for a in fields])
        print(n,flux[-1])
    s.reset_meep()
    raw=root/"raw.npz"
    with raw.open("xb") as f:
        np.savez(f,h=h,y=y,z=z,w=w,e=waves,flux=flux,eps=eps)
    m.save(root/"record.json",dict(key=key,raw=m.sha(raw)))


def manual(h):
    t=(np.arange(1,len(h)+1)[:,None,None]-[0,0,.5,.5])/80
    return np.sum(h*np.exp((2j*np.pi/1.55)*t),axis=0)/(80*np.sqrt(2*np.pi))


def read(case):
    root,key=bind(case)
    p=root/"record.json"
    if m.read(p)!=dict(key=key,raw=m.sha(root/"raw.npz")):
        raise ValueError("Changed run")
    with np.load(root/"raw.npz") as f:
        y,=np.where(np.isclose(f["y"],.1875))
        z,=np.where(np.isclose(f["z"],.0625))
        e=f["e"]
        q=f["flux"]
        a=q/q[:,0:1]
        a[:,0]=-1
        net=d.power(e,f["w"])
        k=max(abs(net[:,1]/net[:,0]-a[:,1]))
        h=f["h"]
        u=np.array([manual(h[:n]) for n in (5346,7746)])
        v=e[:,:,:,y.item(),z.item()]
        err=np.max(np.linalg.norm(u-v,axis=2)/np.linalg.norm(v,axis=2))
        with np.load(m.ROOT/"mask-callback"/"raw.npz") as old:
            delta=np.max(abs(old["eps"]-f["eps"]))
    mirror=np.max(abs(a[:,2::2]-a[:,3::2]))
    repeat=np.max(abs(a-json.loads(gzip.decompress(SOURCE.read_bytes()))["r40"]["flux"]))
    ok=mirror<=1e-8 and k<=.0002 and err<=1e-8 and (repeat<=1e-8 if case=="callback" else delta>1e-6)
    return dict(stamp=m.sha(p),mirror=mirror,flux=a.tolist(),sum=a.sum(axis=1).tolist(),fourier=k,
                sample=err,material=delta,change=repeat,valid=bool(ok),closed=bool(max(abs(a.sum(axis=1)))<=.0002))


if __name__=="__main__":
    if sys.argv[1]!="review":
        drive(sys.argv[1],sys.argv[2:]==["--resume"])
    else:
        rows=list(map(read,CASES))
        match=all(v["valid"] for v in rows) and [v["closed"] for v in rows]==[False,True,True]
        blob=json.dumps(dict(plan=m.sha(PLAN),driver=m.sha(__file__),rows=rows,match=match),allow_nan=False).encode()
        p=m.DOC/"vector-eme-weakmask30.json.gz"
        if p.exists():
            if gzip.decompress(p.read_bytes())!=blob:
                raise ValueError("Replay")
        else:
            with p.open("xb") as f:
                f.write(gzip.compress(blob,mtime=0))
        print(blob.decode())
