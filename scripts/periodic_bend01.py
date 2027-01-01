"""Check if isolated periodic prism samples represent the central straight."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import beat_bend01 as b

c=b.c
PLAN=b.b.PLAN.with_name("circuit01-periodic.txt")
PIN="bc949b9e09d9176a4ffcfece928967b08e163380380ea6ba8641a74281a18cc9"


def uniform(mp,m):
    material=mp.Medium(index=3.48)
    prisms=[]
    for y in (-.312,.312):
        v=[mp.Vector3(x,y+dy,-.125) for x,dy in ((-8.25,-.25),(8.25,-.25),(8.25,.25),(-8.25,.25))]
        prisms.append(mp.Prism(v,height=.25,material=material))
    s=mp.Simulation(cell_size=mp.Vector3(1/m,7,4),dimensions=3,resolution=m,Courant=.5,
        geometry=prisms,k_point=mp.Vector3(1.675),ensure_periodicity=False,
        boundary_layers=[mp.PML(.75,direction=d) for d in (mp.Y,mp.Z)],
        symmetries=[mp.Mirror(mp.Z)],default_material=mp.Medium(index=1.45))
    try:
        s.init_sim()
        grid=s.fields.gv
        for d,component in enumerate((mp.Ex,mp.Ey,mp.Ez)):
            corner=grid.little_owned_corner(component)
            x,y,z=[int(corner.in_direction(i)) for i in (mp.X,mp.Y,mp.Z)]
            ys=np.arange(-2*m+(y%2),2*m+1,2)
            zs=np.arange(z%2,m+1,2)
            a=np.empty((len(ys),len(zs),3),complex)
            for i,u in enumerate(ys):
                for j,t in enumerate(zs):
                    site=mp.ivec(x,int(u),int(t))
                    if not grid.owns(site):
                        raise ValueError(("Boundary",x,y,z,int(u),int(t)))
                    a[i,j]=[s.structure.get_chi1inv(component,k,site) for k in (mp.X,mp.Y,mp.Z)]
            yield d,ys,zs,a
    finally:
        s.reset_meep()


def compare(m):
    if c.sha(PLAN)!=PIN:
        raise ValueError("Plan")
    mp=c.solver()
    mp.verbosity(0)
    pair=b.cross_section(m)
    b.ROOT.mkdir(exist_ok=True,parents=True)
    path=b.ROOT/f"periodic{m}.npz"
    if not path.exists():
        a={}
        for d,ys,zs,data in uniform(mp,m):
            a[f"a{d}"]=data
            a[f"y{d}"]=ys
            a[f"z{d}"]=zs
        c.native.atomic_archive(path,**a)
    sections={}
    metrics=[]
    with np.load(path) as q:
        for d in range(3):
            ys,zs,data=[q[f"{v}{d}"] for v in ("y","z","a")]
            yy,zz,ref=pair[d]
            y,z=(ys-yy[0])//2,(zs-zz[0])//2
            np.testing.assert_array_equal(yy[y],ys)
            np.testing.assert_array_equal(zz[z],zs)
            observed=data[:,:,d].real
            err=abs(observed-ref[np.ix_(y,z)])
            off=data.copy()
            off[:,:,d]-=observed
            metrics.append([int((err>1e-8).sum()),float(err.max()),float(np.max(abs(off)))])
            sections[d]=ys,zs,observed
    print("Tensor",m,metrics,flush=True)
    record=dict(plan=PIN,worker=c.sha(Path(__file__)),data=c.sha(path),tensor=metrics)
    if max(x[2] for x in metrics)<=1e-8:
        beta=b.b.rates(m)[1]
        rows=[]
        ok=True
        for i,f in enumerate(c.model()["frequency_per_um"]):
            rec=b.modes(m,b.guide.BOXES[1],f,sections)
            even,odd=[[v[0] for v in rec if v[1]==sign] for sign in (1,-1)]
            err=None
            if even and odd:
                err=(19*(np.array([even[0],odd[0]])*(2*np.pi*f)-beta[i])).tolist()
            ok=ok and err is not None and max(map(abs,err))<=.12
            rows.append(dict(error=err,modes=rec))
            print(f,err,flush=True)
        record.update(in_range=ok,rows=rows)
    p=path.with_suffix(".check.json")
    if not p.exists():
        with p.open("x") as f:
            json.dump(record,f,allow_nan=False)
    if record!=c.read(p):
        raise ValueError("Changed tensor control")


if __name__=="__main__":
    compare(int(sys.argv[1]))
