"""Preserve the rejected r48 material map before each registered retry."""
import sys
from scripts import refine_weaksolid30 as f
from scripts.refine_weaksolid30 import m,s,v

PLAN=m.DOC/"vector-eme-weakfine30-retry.json"


def geometry(widths,n):
    import meep as mp
    g=v.driver.prism(None,widths)
    g.update(subpixel_tol=1e-10,subpixel_maxeval=1000000)
    if n!=1:
        p,=g["geometry"]
        a=p.vertices
        nodes=[]
        for u,w in zip(a,a[1:]+a[:1]):
            nodes.append(u)
            if abs(w.x-u.x)==3:
                nodes.extend(mp.Vector3(u.x+(w.x-u.x)*i/n,u.y,u.z) for i in range(1,n))
        g["geometry"]=[mp.Prism(vertices=nodes,height=p.height,material=p.material)]
    return g


def setup(n):
    cfg=m.read(PLAN)
    if (cfg["worker"]!=m.sha(f.__file__) or cfg["reference"]!=m.sha(f.PARENT)
        or cfg["failure"]!=m.sha(m.ROOT/"fine"/"masks.json") or n not in (1,2,4)):
        raise ValueError("Parent")
    prior=f.setup()
    failed=[]
    base=s.key()
    for count in (1,2,4):
        p=s.MASK
        row=m.read(p)
        if (row["passed"] or row["key"]!=s.key() or
            any(m.sha(path)!=h for path,h in row["maps"].items())):
            raise ValueError("Changed rejection")
        failed.append(m.sha(p))
        s.ROOT=m.ROOT/f"fine-{count}"
        s.MASK=s.ROOT/"masks.json"
        key=dict(base,parts=count,rejected=list(failed),new_rule=m.sha(PLAN),source_map=m.sha(__file__))
        s.key=lambda:key
        if count==n:
            break
    s.geometry=lambda _,w:geometry(w,n)
    return prior,failed


if __name__=="__main__":
    n=int(sys.argv[1])
    if sys.argv[2:]==["review"]:
        prior=v.study()
        old=v.controls(40)
        row,failed=setup(n)
        if row!=prior:
            raise ValueError("Changed study")
        s.admit()
        data=dict(plan=m.sha(PLAN),worker=m.sha(__file__),rejected=failed,
                  parts=n,mask=m.sha(s.MASK),cuts=m.read(s.MASK)["check"])
        v.archive(v.compare(data,[old,v.controls(48)]),m.DOC/"vector-eme-weakfine30.json.gz")
    else:
        setup(n)
        s.main(sys.argv[2:])
