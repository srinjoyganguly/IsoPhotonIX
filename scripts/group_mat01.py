"""Independent finite-difference and flux checks for MPB guide modes."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scripts import lead_mat01 as l

f = l.f
PLAN = l.PLAN.with_name("group-mat01-plan.json")
PIN = "eabd37099eb4554c6b3f77cca204602af6679e7876234d5f542620fd3085f121"
IDS = [i for i,c in enumerate(l.CASES) if c[1]==4]


def check():
    f.preflight()
    if f.sha(PLAN)!=PIN or f.sha(l.__file__)!=json.loads(PLAN.read_bytes())["lead"]:
        raise ValueError("Registration changed")


def measure(root,i):
    import meep as mp
    from meep import mpb
    check()
    if [f.sha(mpb._mpb.__file__),f.sha(mpb.solver.__file__)]!=l.registration()["mpb"]:
        raise ValueError("Solver changed")
    r,_,odd,target = l.CASES[i]
    y,z,_,info,receipt = l.load(root,i)
    count = 2*r
    v = mp.Vector3
    core = mp.Block(size=v(mp.inf,.5,.25),material=mp.Medium(index=3.48))
    parity = mp.EVEN_Z+(mp.EVEN_Y if odd else mp.ODD_Y)
    def at(k):
        m = mpb.ModeSolver(geometry_lattice=mp.Lattice(size=v(0,5,6)),geometry=[core],
                default_material=mp.Medium(index=1.44),k_points=[v(k)],num_bands=1,
                resolution=count,tolerance=1e-14,deterministic=True,mesh_size=5)
        m.run_parity(parity,False)
        return m
    k = target*info[0]
    freq = [at(k+j*.0002).freqs[0] for j in (-2,-1,1,2)]
    direct = at(k)
    vg = direct.compute_group_velocity_component(v(1))[0]
    def components(get):
        return np.array(get(1,False)).reshape(5*count,6*count,3).transpose(2,0,1)[1:]
    ey,ez = components(direct.get_efield)
    hy,hz = components(direct.get_hfield)
    density = (ey*hz.conj()-ez*hy.conj()).real
    full = density.sum()/count**2
    def indices(u,size):
        step = u*count+size/2
        np.testing.assert_allclose(step,np.rint(step),atol=1e-11,rtol=0)
        return np.rint(step).astype(int)
    grid,_,_ = l.q.basis(root,r)
    finite = np.sum(grid[2]*density[np.ix_(indices(y,5*count),indices(z,6*count))])
    return dict(code=f.sha(__file__),raw=receipt,case=i,freq=freq,full=full,vg=vg,finite=finite,
                target=target,centre=direct.freqs[0],original=info[1])


def statistics(d,modal):
    if d["raw"]!=modal["raw"] or d["code"]!=f.sha(__file__):
        raise ValueError("Different mode")
    a,b,c,e = d["freq"]
    coarse,fine = (e-a)/.0008,(c-b)/.0004
    ref = (4*fine-coarse)/3
    if ref<=0:
        raise ArithmeticError("Nonpositive slope")
    compare = np.array([coarse,fine,d["vg"],d["full"],d["original"],modal["full"]])
    errors = abs(compare/ref-1)
    flux = d["finite"]/d["full"]
    fractions = abs(np.array([d["finite"]/modal["finite"],flux/modal["ratio"]])-1)
    balanced = abs(d["centre"]-d["target"])<=1e-7 and np.all(errors[:4]<=1e-5)
    return dict(data=d,slope=ref,change=errors.tolist(),fraction=fractions.tolist(),
                balanced=bool(balanced),passed=bool(balanced and np.all(errors<=1e-5)
                and np.all(fractions<=1e-5) and modal["passed"]))


def review(path,prior):
    if f.sha(PLAN)!=PIN:
        raise ValueError("Plan")
    records = json.loads(gzip.decompress(prior.read_bytes()))["controls"]
    cases = [v["modal"] for mesh in records for row in mesh for v in row]
    results = []
    for i,m in zip(IDS,cases,strict=True):
        d = json.loads((path/f"lead{i}.json").read_bytes())
        if d["case"]!=i:
            raise ValueError("Case")
        results.append(statistics(d,m))
    return dict(plan=PIN,prior=f.sha(prior),results=results)


if __name__=="__main__":
    folder = Path(sys.argv[1])
    if len(sys.argv)==3:
        folder.mkdir(exist_ok=True)
        for i in IDS:
            path = folder/f"lead{i}.json"
            if not path.exists():
                f.write(path,measure(Path(sys.argv[2]),i))
            print(i,path.read_text(),flush=True)
    else:
        s = json.dumps(review(folder,Path(sys.argv[2])),separators=(",",":"),allow_nan=False)
        with Path(sys.argv[3]).open("xb") as out:
            out.write(gzip.compress(s.encode(),mtime=0))
