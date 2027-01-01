"""Recover both directional amplitudes from signed power differences."""
import numpy as np
from scripts import span_weak01 as s


def polar(x,y,r,L):
    def power(v):
        return s.f.staggered(v,(5*r//2,L*r,L*r),0,r)
    p = power(y)
    if not p>0:
        raise ValueError("Basis")
    def extract(sign):
        z = [u if i<2 else sign*u for i,u in enumerate(y)]
        return sign*sum(q*power([u+q*v for u,v in zip(x,z,strict=True)])
                        for q in (1,1j,-1,-1j))/(4*np.sqrt(p))
    return np.array([extract(1),extract(-1)])


def verify(mp,t):
    d = s.load(t.m,"span-review-weak01")
    cfg = s.wire.protocol(t)
    errors = []
    for k,r in enumerate(t.R):
        base = {v["width"]:s.profile(mp,t,r,v) for v in cfg["rows"] if v["mesh"]==r}
        for j,(a,b) in enumerate(((500,500),(460,460),(460,500),(500,460))):
            path = s.wall.ROOT/f"{r}-7" if a==b==460 else s.ROOT/f"{r}-{a}-{b}"
            key = t.m.read(path/"complete.json")["key"]
            rec,scan = s.read(t.m,r,path,key,base,(a,b))
            if rec!=d["runs"][k][j]:
                raise ValueError("Acquisition")
            for i in (0,1):
                with np.load(path/f"face-{i}.npz") as f:
                    for L,h in ((5,0),(7,7)):
                        for e,w in enumerate((a,b)):
                            x = [f[f"{e}-{h}-{n}"] for n in range(4)]
                            z = polar(x,base[w][0][L],r,L)
                            errors.append(abs(z-scan[L][i,e,:2]))
    if len(errors)!=64 or not np.max(errors)<=1e-12:
        raise ValueError(errors)
    print("Forward/backward maxima",np.max(errors,axis=0))


if __name__=="__main__":
    with s.f.model.session() as (mp,t,_,_):
        verify(mp,t)
