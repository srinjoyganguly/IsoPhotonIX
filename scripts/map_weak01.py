"""A diagonal constitutive rule for the abrupt lossless strip junction."""
from contextlib import contextmanager
from functools import lru_cache
from itertools import product
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scripts import measure_weak_index as g

ROOT = Path("datasets/weak01/diagonal")
PLAN = "c577a57a713cc11c53b4024015d2c813a64a4cc43d6d041e00bc0745d927c604"


def diagonal(r,a,b,x,y,z):
    """Lengths in µm. Harmonic average along E, arithmetic transverse to E."""
    def fraction(f):
        return min(1.,max(0.,.5+r*f))

    def rise(f):
        return 1/(f/g.C+(1-f)/g.B)-g.B

    left = fraction(-x)
    u,v = (fraction(w/2-abs(y)) for w in (a,b))
    q = fraction(.11-abs(z))
    x_fill = min(u,v)*(g.C-g.B)+max(u-v,0)*rise(left)+max(v-u,0)*rise(1-left)
    return (g.B+q*x_fill,
            g.B+q*(left*rise(u)+(1-left)*rise(v)),
            g.B+(left*u+(1-left)*v)*rise(q))


def reference(r,a,b,site,d):
    """Independent integration by splitting the cube at every interface."""
    def slices(t,cuts):
        lo,hi = (t-.5/r,t+.5/r)
        points = sorted({lo,hi,*(v for v in cuts if lo<v<hi)})
        return [((u+v)/2,(v-u)*r) for u,v in zip(points,points[1:])]

    cuts = [(0,),(-a/2,a/2,-b/2,b/2),(-.11,.11)]
    total = {}
    for cube in product(*(slices(t,c) for t,c in zip(site,cuts))):
        (x,y,z),length = zip(*cube)
        eps = g.C if abs(z)<.11 and abs(y)<(a if x<0 else b)/2 else g.B
        key = cube[:d]+cube[d+1:]
        total[key] = total.get(key,0.)+length[d]/eps
    return sum(u*v/inv for ((_,u),(_,v)),inv in total.items())


def geometry(mp,r,widths):
    a,b = widths

    @lru_cache(maxsize=256)
    def medium(diag):
        return mp.Medium(epsilon_diag=mp.Vector3(*diag))

    def solid(p):
        return medium(diagonal(r,a,b,p.x,p.y,p.z))
    solid.do_averaging = False
    return dict(geometry=[mp.Block(size=mp.Vector3(mp.inf,.75,.5),material=solid)])


def audit(mp,sim,r,a,b,cuts):
    """Read native staggered sites, including mixed cells and their neighbours."""
    gv = sim.fields.gv
    axes = (mp.X,mp.Y,mp.Z)
    out = []
    for d,c in enumerate((mp.Ex,mp.Ey,mp.Ez)):
        origin = gv.little_owned_corner(c)
        offsets = [origin.in_direction(j)%2 for j in axes]
        if offsets != [int(i==d) for i in range(3)]:
            raise ValueError("Yee positions")
        xs = {round(x*2*r) for x in cuts}
        xx = sorted({v+i for v in xs for i in range(-2,3) if (v+i)%2==offsets[0]})
        yz = [range(o,int(2*r*w)+4,2) for o,w in zip(offsets[1:],(max(a,b)/2,.11))]
        count,error = 0,0.
        for ijk in product(xx,*yz):
            point = mp.ivec(*ijk)
            if not gv.owns(point):
                raise ValueError(("Unowned site",ijk))
            site = tuple(i/(2*r) for i in ijk)
            eps = reference(r,a,b,site,d)
            actual = [sim.structure.get_chi1inv(c,q,point) for q in axes]
            err = np.max(abs(np.array(actual)-np.eye(3)[d]/eps))
            if not np.isfinite(err):
                raise ValueError("Nonfinite tensor")
            error = max(error,err)
            count += 1
        out.append([count,error])
    return out


def pilot(mp):
    r,a,b = 16,.38,.30
    sim = mp.Simulation(cell_size=mp.Vector3(2,2,2),resolution=r,k_point=mp.Vector3(),
        default_material=mp.Medium(epsilon=g.B),eps_averaging=True,
        symmetries=[mp.Mirror(mp.Y),mp.Mirror(mp.Z)],**geometry(mp,r,(a,b)))
    try:
        sim.init_sim()
        return audit(mp,sim,r,a,b,[-.5,0,.5])
    finally:
        sim.reset_meep()


def passed(rows):
    return len(rows)==3 and all(n>0 and 0<=e<=1e-8 for n,e in rows)


def native():
    import meep as mp
    from scripts import measure_weaksolid30 as s
    m = s.m
    p = m.DOC/"map-weak01.json"
    if (m.sha(p)!=PLAN or any(m.sha(k)!=v for k,v in m.read(p)["pins"].items())
        or mp.count_processors()!=1 or mp.is_single_precision() or mp.__version__!="1.35.0"
        or len(os.sched_getaffinity(0))!=1 or os.environ.get("CUDA_VISIBLE_DEVICES")!=""
        or m.sha(mp._meep.__file__)!=m.read(m.PLAN)["native"]):
        raise ValueError("Native CPU or identity mismatch")
    mp.verbosity(0)
    return mp,s

@contextmanager
def session():
    mp,s = native()
    m = s.m
    plan = s.key()
    plan.update(model="Analytic diagonal tensor",extension=PLAN,diagonal=m.sha(__file__))
    pilot_rows = pilot(mp)
    if not passed(pilot_rows):
        raise ValueError(("Pilot",pilot_rows))
    frame,source = s.frame,s.source

    def material(r):
        return patch.object(s,"geometry",lambda _,v:geometry(mp,r,v))

    def checked(r,a,b):
        rows = []
        class Observe(mp.Simulation):
            def init_sim(self,*args,**kw):
                value = super().init_sim(*args,**kw)
                if not rows:
                    rows.extend(audit(mp,self,r,a/1000,b/1000,[-1.875,-1.25,-1,0,1,1.25]))
                return value
        with material(r),patch.object(mp,"Simulation",Observe):
            data = frame(r,a,b)
        tensor = s.stage(r)/(s.tag(a,b)+".json")
        item = dict(key=plan,r=r,a=a,b=b,rows=rows)
        if not tensor.exists():
            m.save(tensor,item)
        if not passed(rows) or m.read(tensor)!=item:
            raise ValueError(("Site checks",item))
        return data

    def probe(r,w,new=False):
        with material(r):
            return source(r,w,new)
    with patch.multiple(s,ROOT=ROOT,MASK=ROOT/"masks.json",frame=checked,source=probe,key=lambda:plan):
        yield mp,s,material,pilot_rows


def verify(s):
    s.masks()
    rows = []
    for r,a,b in ((r,*u) for r in s.R for u in s.PAIRS):
        path = s.stage(r)/(s.tag(a,b)+".json")
        check = s.m.read(path)
        if check!=dict(key=s.key(),r=r,a=a,b=b,rows=check["rows"]) or not passed(check["rows"]):
            raise ValueError("Site identity")
        rows.append(dict(id=s.m.sha(path),sites=check["rows"]))
    return rows


if __name__=="__main__":
    with session() as (_,s,_,rows):
        cmd,*args = sys.argv[1:]
        if cmd=="maps":
            s.masks(True)
            print(rows,verify(s))
        elif cmd=="sources":
            verify(s)
            for r,w in product(s.R,s.W):
                print(r,w,s.source(r,w,True))
            s.admit(True)
        else:
            raise ValueError("Use maps or sources")
