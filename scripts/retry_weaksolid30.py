"""Sequential mask controls. Keep the rejected worker unchanged."""
import sys
from scripts import measure_weaksolid30 as s
from scripts.measure_weaksolid30 import m

PLAN=m.DOC/"vector-eme-weaksolid30-retry.json"
geometry,key=s.geometry,s.key


def priority(tag,widths):
    g=geometry(tag,widths)
    g["geometry"].reverse()
    return g


def prism(_,widths):
    import meep as mp
    from measure_vector_step_meep import CORE
    a,c=[w/2 for w in widths]
    bottom=[(-3,-a),(0,-a)]+([(0,-c)] if a!=c else [])+[(3,-c)]
    xy=bottom+[(x,-y) for x,y in reversed(bottom)]
    v=[mp.Vector3(x,y,-.11) for x,y in xy]
    return dict(geometry=[mp.Prism(vertices=v,height=.22,material=mp.Medium(epsilon=CORE))],
                subpixel_tol=1e-8,subpixel_maxeval=100000)


def use(kind):
    p=m.read(PLAN)
    if m.sha(s.__file__)!=p["worker"] or m.sha(m.ROOT/"solid"/"masks.json")!=p["original"]:
        raise ValueError("Parent")
    if kind=="prism" and m.read(m.ROOT/"priority"/"masks.json")["passed"]:
        raise ValueError("Priority already passed")
    s.geometry={"priority":priority,"prism":prism}[kind]
    s.key=lambda:dict(key(),model=kind,retry=m.sha(PLAN),extension=m.sha(__file__))
    s.ROOT=m.ROOT/kind
    s.MASK=s.ROOT/"masks.json"


if __name__=="__main__":
    use(sys.argv[1])
    s.main(sys.argv[2:])
