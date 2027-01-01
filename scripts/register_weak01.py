"""Smoothed periodic guide with no parity constraint. Parameters are half cells."""
from pathlib import Path
import os
import resource
import sys
import time

import meep as mp
import numpy as np
from scripts import limit_weakmpb30 as prior, refine_weakmpb30 as r
from scripts.direct_weakmpb30 import CLAD, CORE, FREQ, c, external, joint, m, mpb, s, v

ROOT = Path("datasets/weak01")
PLAN = "e4b42ee1cd82ea5a148a7ea190e6c0f10d023bd239f069954b99d56d4ccd6b1d"


LEGACY = "e3510c744a343ffeb196be4d43fb7213e114fd12dc22f021fa2a47ced20eb3e1"


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def bind(h):
    path = m.DOC/"register-weak01.json"
    files = [prior.__file__, r.__file__, r.b.__file__, "scripts/check_third_meep_source.py",
             m.DOC/"vector-eme-weakmpb30-200.json.gz"]
    check(m.sha(path)==PLAN and list(map(m.sha,files))==m.read(path)["pins"], "identity")
    prior.run(False)
    name = "640" if h==80 else f"{h}-8"
    old = r.b.ROOT/(name+".json")
    raw = old.with_suffix(".npz")
    check(m.sha(raw)==m.read(old)["data"], "prior archive")
    return raw


def controls(a):
    refs = [[joint(x) for x in external(p,.46,c.T)] for p in (m.EME,s.z.REF)]
    signed = np.stack(list(map(joint,a)))
    overlap = abs(signed.conj() @ np.swapaxes(refs,1,2))
    other = np.maximum(overlap[:,2,:2].max(axis=1), overlap[:,[0,1,3],2].max(axis=1))
    e,z,h,k = a[2]
    power = np.trapezoid(np.trapezoid((e*k.conj()-z*h.conj()).real,c.T),c.T)
    return float(min(overlap[:,2,2])), float(min(overlap[:,2,2]-other)), float(power)


def fill(h,i,j):
    def axis(length,offset):
        x = np.arange(-4*h,4*h)-offset/2
        return np.diff((np.r_[x,x[-1]+1]-.5).clip(-length*h/2,length*h/2))
    return CLAD+(CORE-CLAD)*np.outer(axis(.46,i),axis(.22,j))


def solve(h,i,j,old):
    offset = v(0,i/(2*h),j/(2*h))
    key = dict(h=h,i=i,j=j,plan=PLAN,solver=m.sha(__file__),parent=m.sha(old))
    path = ROOT/f"block-{h}-{i}{j}"
    mark,raw,root = [path.with_suffix(ext) for ext in (".json",".npz",".root")]
    if (h,i,j)==(80,0,0) and mark.exists() and m.read(mark)["key"]["solver"]==LEGACY:
        key["solver"]=LEGACY
    if not mark.exists():
        check(not raw.exists(), "partial archive")
        core = mp.Block(size=v(mp.inf,.46,.22), center=offset, material=mp.Medium(epsilon=CORE))
        u = mpb.ModeSolver(geometry_lattice=mp.Lattice(size=v(0,8,8)),resolution=h,
              geometry=[core],default_material=mp.Medium(epsilon=CLAD),
              tolerance=1e-12,deterministic=True,mesh_size=3)
        start = time.monotonic()
        if not root.exists():
            k, = u.find_k(0,FREQ,3,3,v(1),1e-9,1.47*FREQ,1.42*FREQ,1.53*FREQ)
            m.save(root,dict(key=key,k=k,seconds=time.monotonic()-start))
        item = m.read(root)
        check(item["key"]==key, "root identity")
        k = item["k"]
        print("Root", k, item["seconds"], flush=True)
        start = time.monotonic()
        u.num_bands = 4
        u.k_points = [v(k)]
        u.run_parity(0,False)
        eps = np.asarray(u.get_epsilon())
        delta = max(abs(u.get_epsilon_point(p+offset)-d) for p,d in ((v(),CORE),(v(0,.75),CLAD)))
        def sample(b,get):
            get(b,False)
            def pair(y,z):
                a = u.get_field_point(v(0,y,z)+offset)
                return a.y,a.z
            return np.array([[pair(y,z) for z in c.T] for y in c.T]).transpose(2,0,1)
        fields = np.array([np.vstack([sample(b,get) for get in (u.get_efield,u.get_hfield)])
                           for b in (1,2,3,4)])
        with raw.open("xb") as f:
            np.savez_compressed(f,epsilon=eps,fields=fields)
        m.save(mark,dict(key=key,root=m.sha(root),data=m.sha(raw),n=k/FREQ,delta=delta,
                         freq=list(u.freqs),velocity=list(u.compute_group_velocity_component(v(1))),
                         fields_s=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    rec=m.read(mark)
    check(rec["key"]==m.read(root)["key"]==key and m.sha(root)==rec["root"]
          and rec["n"]==m.read(root)["k"]/FREQ and m.sha(raw)==rec["data"],"case identity")
    with np.load(raw) as a,np.load(old) as b:
        fields=a["fields"]
        eps=a["epsilon"]
        check(eps.shape==(8*h,8*h) and fields.shape==(4,4,101,101), "shape")
        error=float(abs(eps-fill(h,i,j)).max())
        prior_match=float(abs(np.vdot(joint(fields[2]),joint(b["fields"][0]))))
    change=rec["n"]-m.read(old.with_suffix(".json"))["n"]
    match,margin,power=controls(fields)
    ok=(match>=.95 and margin>=.05 and power>0 and rec["delta"]<=1e-7 and error<=1e-8
        and abs(rec["freq"][2]/FREQ-1)<=1e-5 and rec["velocity"][2]>0 and rec["n"]>np.sqrt(CLAD)
        and ((i,j) not in [(0,0),(2,2)] or (abs(change)<=1e-6 and prior_match>=.999999)))
    return dict(id=m.sha(mark),n=rec["n"],fill=error,match=match,margin=margin,power=power,
                old_match=prior_match,shift=change,ok=bool(ok))


if __name__=="__main__":
    h,i,j=map(int,sys.argv[1:])
    check(h in (80,120,160) and ((i in (0,1) and j in (0,1)) or (h,i,j)==(80,2,2)), "coordinates")
    check(len(os.sched_getaffinity(0))==1 and os.environ.get("CUDA_VISIBLE_DEVICES")=="", "CPU only")
    ROOT.mkdir(exist_ok=True,parents=True)
    if h>80:
        base=bind(80)
        for code in (0,2):
            check((ROOT/f"block-80-{code}{code}.json").is_file(), "missing control")
            check(solve(80,code,code,base)["ok"], "stop finer grids")
    row=solve(h,i,j,bind(h))
    print(row)
    check(row["ok"],"registration control failed")
