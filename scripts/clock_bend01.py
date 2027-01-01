"""Require the original four-port DFT and augmented DFT tests simultaneously."""
from pathlib import Path
import shutil
import sys

import numpy as np
from scripts import bend01 as b

c,r = b.c,b.r
PIN = "84e058fc10497c9e1989e8f95ec4880b03eaf4318400d013e7003b2c514020b3"


def identify(folder,key):
    if c.sha(b.PLAN.with_name("circuit01-clock.txt"))!=PIN:
        raise ValueError("Clock protocol")
    prior = r.stage(folder,key) if (folder/"stage.json").exists() else None
    return b.ROOT/"exact"/folder.name,dict(key,exact=PIN,guard=c.sha(Path(__file__)),earlier=prior)


def seed(src,out,key):
    """Start one checkpoint before the last to observe both terminal increments."""
    p = c.read(src/"checkpoint.json")
    y = c.read(src/"stage.json")
    h = y["stage"]["history"]
    if (p["identity"]!=y["key"] or p["history"]!=h[:len(p["history"])]
            or p["series"]!=y["stage"]["series"]):
        raise ValueError("Parent restart")
    series = p["series"][:-1] or p["series"]
    step,fields,dft,_ = series[-1]
    slot = "odd" if step%(128*key["mesh"]) else "even"
    for ext,digest in ((".h5",fields),(".npz",dft)):
        path = src/(slot+ext)
        if c.sha(path)!=digest:
            raise ValueError(path)
        dest = out/path.name
        if not dest.exists():
            shutil.copyfile(path,dest)
        if c.sha(dest)!=digest:
            raise ValueError(dest)
    # Combined peaks through the later checkpoint are valid at the earlier
    # run's stop. Decisions before the original stopping time are disabled.
    h = h[:step//(16*key["mesh"])]
    p.update(identity=key,slot=slot,steps=step,sha=[fields,dft],series=series,history=h)
    c.native.atomic_json(out/"checkpoint.json",p)


def vector(arrays):
    a = np.concatenate([arrays[k+str(j)] for j in range(4) for k in "EH"])
    if not np.isfinite(a).all():
        raise ValueError("Invalid DFT")
    return a


def good(rows):
    return len(rows)>=2 and all(t>75 and 0<=d<=.002 for t,_,_,d in rows[-2:])


class Guard:
    def __init__(self,mp,sim,mon,src,out,key):
        self.mp,self.sim,self.mon = mp,sim,mon
        self.src,self.out,self.key = src,out,key

    def __getattr__(self,k):
        return getattr(self.sim,k)

    def run(self,*callbacks,until):
        path = self.out/"ports.json"
        old = self.key["earlier"]
        saved = c.read(path) if path.exists() else dict(key=self.key,rows=[],same=False)
        if saved["key"]!=self.key:
            raise ValueError("Clock identity")
        rows = []
        prev = None
        peak = 0.
        if self.sim.timestep():
            t = self.sim.meep_time()
            prev = vector(c.data(self.sim,self.mon))
            rows = [x for x in saved["rows"] if x[0]<=t]
            if not rows and old:
                # Use a lower bound on the previous peak, never an upper one.
                peak = float(np.linalg.norm(prev))
                rows.append([t,peak,None,1.])
            if not rows or rows[-1][0]!=t or rows[-1][1]!=np.linalg.norm(prev):
                raise ValueError("Restart sample")
            peak = max(x[1] for x in rows)
        saved["rows"] = rows
        four = {i:self.mon[i] for i in range(4)}

        def observe(s):
            nonlocal prev,peak
            t = float(s.meep_time())
            if rows and t==rows[-1][0]:
                return
            v = vector(c.data(s,four))
            value = float(np.linalg.norm(v))
            change = None if prev is None else float(np.linalg.norm(v-prev))
            peak = max(peak,value)
            rows.append([t,value,change,change/peak if peak and change is not None else 1.])
            prev = v
            c.native.atomic_json(path,saved)

        def done(s):
            if old and s.timestep()<old[1]:
                return False
            if old and s.timestep()==old[1]:
                data = c.data(s,self.mon)
                with np.load(self.src/"fields.npz") as raw:
                    if len(raw.files)!=52 or any(raw[k].tobytes()!=data[k].tobytes() for k in raw.files):
                        raise ValueError("Original fields did not repeat")
                saved["same"] = True
                c.native.atomic_json(path,saved)
            return until(s) and (s.meep_time()>=375 or good(rows))
        self.sim.run(self.mp.at_every(8.,observe),*callbacks,until=done)


def check(folder,key):
    a = c.read(folder/"ports.json")
    rows = a["rows"]
    y = c.read(folder/"stage.json")
    t = y["stage"]["history"]
    if (a["key"]!=key or a["same"]!=bool(key["earlier"]) or not good(rows)
            or [x[0] for x in rows]!=[v[0] for v in t[-len(rows):]]
            or rows[0][0]!=8 and not key["earlier"]):
        raise ValueError("Four-port clock")
    peak = 0.
    for i,(_,norm,delta,relative) in enumerate(rows):
        peak = max(peak,norm)
        if not norm>=0 or relative!=(delta/peak if peak and i else 1.):
            raise ValueError("Increment")
    return max(v[-1] for v in rows[-2:])


def acquire(m,L):
    mp = c.solver()
    mp.verbosity(0)
    s,mon,src,key,ref,_ = b.build(mp,m,L)
    out,key = identify(src,key)
    out.mkdir(exist_ok=True,parents=True)
    if key["earlier"] and not (out/"checkpoint.json").exists():
        seed(src,out,key)
    s.load_minus_flux_data(mon[3],b.incident(ref,m))
    print("Ready",key,flush=True)
    c.save(Guard(mp,s,mon,src,out,key),mon,out,key)
    print(r.stage(out,key),check(out,key),flush=True)
    s.reset_meep()


if __name__=="__main__":
    acquire(*map(int,sys.argv[1:]))
