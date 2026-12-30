"""Final prism admission. Abutting blocks remain static controls."""
import sys
import numpy as np

from scripts import resolve_weakfine30 as r
from scripts.resolve_weakfine30 import m,s,v

PLAN=m.DOC/"vector-eme-weakfine30-match.json"


def setup(block=False):
    cfg=m.read(PLAN)
    if cfg["worker"]!=m.sha(r.__file__) or cfg["tight"]!=m.sha(m.ROOT/"fine-1"/"masks.json"):
        raise ValueError("Prior")
    # Recheck both failed material scans and retain the full ancestry.
    prior,failed=r.setup(2)
    key=dict(s.key(),parts="adjacent" if block else 5,last=m.sha(PLAN),extension48=m.sha(__file__))
    s.key=lambda:key
    s.ROOT=m.ROOT/("adjacent" if block else "fine-5")
    s.MASK=s.ROOT/"masks.json"
    s.geometry=adjacent if block else lambda _,w:r.geometry(w,5)
    return prior,failed


def adjacent(_,widths):
    import meep as mp
    from measure_vector_step_meep import CORE
    solids=[mp.Block(size=mp.Vector3(3,w,.22),center=mp.Vector3(x),material=mp.Medium(epsilon=CORE))
            for x,w in zip((-1.5,1.5),widths)]
    return dict(geometry=solids,subpixel_tol=1e-10,subpixel_maxeval=1000000)


def blocks():
    setup(True)
    try:
        s.main(["maps"])
    except ValueError as e:
        if str(e)!="Terminal masks":
            raise
    d=m.read(s.MASK)
    def infinite(tag,w):
        g=v.driver.geometry(tag,w)
        g.update(subpixel_tol=1e-10,subpixel_maxeval=1000000)
        return g
    s.geometry=infinite
    errors=[]
    for w in s.W:
        p=s.stage(48)/f"single-{w}.npz"
        if not p.exists():
            with p.open("xb") as f:
                np.savez_compressed(f,**s.frame(48,w,w))
        with np.load(p) as f,np.load(s.stage(48)/(s.tag(w,w)+".npz")) as g:
            errors.append(np.max(abs(f["epsilon"]-g["epsilon"]),axis=(1,2)).tolist())
    data=dict(mask=m.sha(s.MASK),step=d["check"],straight=errors,
              passed=bool(d["passed"] and np.max(errors)<=1e-6))
    v.archive(data,m.DOC/"vector-eme-weakfine30-blocks.json.gz")


if __name__=="__main__":
    if sys.argv[1:]==["blocks"]:
        blocks()
    elif sys.argv[1:]==["review"]:
        prior=v.study()
        old=v.controls(40)
        row,failed=setup()
        if prior!=row:
            raise ValueError("Baseline")
        s.admit()
        data=dict(plan=m.sha(PLAN),worker=m.sha(__file__),mask=m.sha(s.MASK),
                  rejected=failed,cuts=m.read(s.MASK)["check"])
        v.archive(v.compare(data,[old,v.controls(48)]),m.DOC/"vector-eme-weakfine30.json.gz")
    else:
        setup()
        s.main(sys.argv[1:])
