"""Forecast and acquire two new parallel lengths in the 19 µm through path."""
from copy import deepcopy
import gzip
from hashlib import sha256
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scripts import bend30_cuts as cuts, review_bend30_cuts as old

c,r = cuts.c,cuts.prior
ROOT = Path("datasets/circuit01")
PLAN = c.PLAN.with_name("circuit01-protocol.json")
FORECAST = PLAN.with_name("circuit01-prediction.json.gz")
PIN = "47460b0b5c848d0b0e285da5eef2ab08d6e810d1e35915da307770803e06257f"
MESHES = (16,20,24,28)


def check_plan():
    if c.sha(PLAN)!=PIN:
        raise ValueError("Different experiment")
    old.path.study()  # Pins the native columns, references and independently measured bands.
    if c.sha(old.OUT)!="c69a5697ef29c29671b1e8ab6a334ccea9d8e065efbc75b86278329b526c16f6":
        raise ValueError("Original patch phases")


def translate(x,L):
    """Translate vertices rigidly on either side of the two interaction centres."""
    if L not in (1,2,3):
        raise ValueError(L)
    return np.where(abs(x)<9.5, np.sign(x)*np.sign(abs(x)-4.75)*(L-2)/2, 0.)


def geometry(model,L):
    cfg = deepcopy(model)
    for polygon in cfg["polygons"]:
        before = old.path.lengths(polygon)
        for v in polygon:
            v[0] += float(translate(v[0],L))
        after = old.path.lengths(polygon)
        np.testing.assert_allclose(after,[before[0],2*L],atol=1e-12,rtol=0)
    x = cuts.X+translate(cuts.X,L)
    np.testing.assert_array_equal(-np.diff(x),[1.75-L/2,3,L,3,1.75-L/2]*2)
    return cfg,x


def transfer(s,delta):
    """Frequency by cross/bar amplitudes, frequency by +/- phase increments in radians."""
    if (s.shape!=delta.shape or s.ndim!=2 or s.shape[1]!=2 or np.iscomplexobj(delta)
            or not np.isfinite([s,delta]).all()):
        raise ValueError("Invalid column or phase shift")
    x,b = s.T
    a,d = np.stack([b+x,b-x])*np.exp(1j*delta.T)
    if np.min(abs(np.stack([a,d]))**2)<=.02:
        raise ValueError("Weak parity")
    pair = np.stack([a-d,a+d],1)/2
    common = np.mean(delta,axis=1,keepdims=True)
    angle = delta[:,:1]-common
    split = s*np.cos(angle)+1j*s[:,::-1]*np.sin(angle)
    np.testing.assert_allclose(pair,split*np.exp(1j*common),atol=1e-13,rtol=0)
    return pair,split


def rates(m):
    f = np.asarray(c.model()["frequency_per_um"])
    h,mean,p = old.archived(m,f)
    k = str(m)
    if m<24:
        t = r.packet("circuit-junction-prediction")["models"][k]["channels"]
        if not all(v["eligible"] for v in t):
            raise ValueError("Parent fit")
        bands = [v for row in t for v in row["parities"]]
        row = r.packet("circuit-bend-opposite")[k]
    else:
        t = r.packet("circuit-bend30-prediction")["modes"][k]
        if not t["eligible"]:
            raise ValueError("Missing bands")
        bands = t["bands"]
        row = r.packet("circuit-bend30")["stages"][k]
    beta = 2*np.pi*f[:,None]*np.array([a["index"] for a in bands]).reshape(3,2)
    offset = np.angle(h*np.exp(-19j*mean))
    if (max(abs(abs(h)**2-1))>.035 or max(abs(offset))>np.pi/2
            or not np.all(beta[:,0]>beta[:,1])):
        raise ValueError("Unusable reference")
    return r.column(row["s"]),beta,mean+offset/19


def prediction():
    check_plan()
    rows = {}
    for m in MESHES:
        col,beta,straight = rates(m)
        for L in (1,3):
            main,split = transfer(col[:,:2],2*(L-2)*(beta-straight[:,None]))
            rows[f"{m}-{L}"] = dict(primary=c.native.as_pairs(main),split=c.native.as_pairs(split))
    return r.b.encoded(dict(plan=PIN,worker=c.sha(Path(__file__)),rows=rows))


def sources(m):
    if m!=28:
        return cuts.sources(m)[:-1]
    a = r.packet("circuit-bend30")["stages"]["28"]
    for folder,name in (("ref28","reference"),("device28","device")):
        p = c.ROOT/folder/"stage.json"
        row = c.read(p)
        if (c.sha(p)!=a[name][0] or row["raw"]!=c.sha(p.with_name("fields.npz"))
                or not c.parent.settled(row["stage"],m)):
            raise ValueError(p)
    p = c.ROOT/"mask28"/"material.json"
    if c.sha(p)!=row["key"]["masks"][3]:
        raise ValueError(p)
    return (c.model(),c.ROOT/"ref28"/"fields.npz",p.with_name("structure.h5.gz"),c.read(p),
            c.ROOT/"device28"/"fields.npz")


def slide(tensor,x,m,L):
    idx = np.arange(len(x))
    step = translate(x,L)*m
    np.testing.assert_array_equal(step,step.astype(int))
    def remap(direction):
        # Fill each extension from its own uniform end, preserving Yee offsets.
        src = idx-direction*step.astype(int)
        for left in (-9.5,-4.75,0.,4.75):
            i = idx[(x>left)&(x<left+4.75)]
            src[i] = np.clip(src[i],i[0],i[-1])
        return src
    shifted = tensor[remap(1)]
    # The inverse must recover even the end cells and all staggered interface values.
    np.testing.assert_array_equal(shifted[remap(-1)],tensor)
    return shifted


def material(mp,cfg,m,L,file,info,folder):
    import h5py
    mask = folder/"structure.h5"
    with gzip.open(file) as src,mask.open("xb") as dst:
        shutil.copyfileobj(src,dst)
    if c.sha(mask)!=info["file"]:
        raise ValueError("Parent structure")
    # Establish the exact lattice (including Meep's asymmetric halo on the mirror).
    s = mp.Simulation(cell_size=mp.Vector3(*cfg["cell"]),resolution=m,
                    symmetries=[mp.Mirror(mp.Z)],boundary_layers=[mp.PML(cfg["pml_um"])])
    s.init_sim()
    g = s.structure.get_chunk_volumes()[17]
    dims = np.array([g.nx(),g.ny(),g.nz()])+1
    if [g.stride(i) for i in range(3)]!=[dims[1]*dims[2],dims[2],1]:
        raise ValueError("Yee strides")
    checks = []
    with h5py.File(mask,"r+") as h:
        a = h["chi1inv"][:]
        if sha256(a).hexdigest()!=info["active"]:
            raise ValueError("Parent tensor")
        for (j,d),sl in c.parent.w.blocks(h["num_chi1inv"][:],len(a)):
            if sl.stop-sl.start!=dims.prod():
                continue
            j,d = int(j),int(d)
            v = a[sl].reshape(dims)
            if (j,d) not in ((0,0),(1,1),(4,2)):
                if np.any(v):
                    raise ValueError("Unexpected cross terms")
                continue
            x,y,z = [(g.iloc(j,0).in_direction(i)+2*np.arange(n))/(2*m) for i,n in enumerate(dims)]
            np.testing.assert_array_equal(slide(v,x,m,2),v)
            new = slide(v,x,m,L)
            k = int(np.argmax(abs(new-v)))
            q = np.unravel_index(k,dims)
            xyz = [float(u[i]) for u,i in zip((x,y,z),q)]
            np.testing.assert_allclose([g.loc(j,k).in_direction(i) for i in range(3)],xyz,atol=1e-14,rtol=0)
            if abs(new[q]-v[q])<.1:
                raise ValueError("Bend did not move")
            v[:] = new
            checks.append([j,d,xyz,float(v[q])])
        if len(checks)!=3 or not np.isfinite(a).all():
            raise ValueError("Diagonals")
        h["chi1inv"][:] = a
    s.reset_meep()
    return checks,sha256(a).hexdigest()


def attach(mp,s,mon,x):
    for j,(xx,y) in enumerate(zip(x,cuts.Y,strict=True)):
        for i,sy in enumerate((y,-y)):
            v = mp.FluxRegion(center=mp.Vector3(xx,sy),size=mp.Vector3(0,.125,.125),direction=mp.X)
            mon[10+2*j+i] = s.add_flux(1/1.55,.04,3,v,decimation_factor=1)


def build(mp,m,L):
    if m not in MESHES or L not in (1,3) or prediction()!=FORECAST.read_bytes():
        raise ValueError("Unregistered prediction")
    model,ref,file,info,_ = sources(m)
    cfg,x = geometry(model,L)
    folder = ROOT/f"{m}-{L}"
    folder.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=folder) as temp:
        path = Path(temp)
        checks,active = material(mp,cfg,m,L,file,info,path)
        class Replay:
            def __getattr__(self,name):
                return getattr(mp,name)

            def Simulation(self,**kw):
                kw["geometry"] = []
                s = mp.Simulation(**kw)
                s.load(temp,load_fields=False)
                return s
        s,mon = c.native.build_simulation(Replay(),cfg,3,m,False)
        r.d.verify(s,path,checks,mp)
    attach(mp,s,mon,x)
    key = dict(c.key(mp,24),mesh=m,worker=c.sha(Path(__file__)),length=L,protocol=PIN,
               forecast=c.sha(FORECAST),reference=c.sha(ref),original=info["active"],active=active)
    return s,mon,folder,key,ref,cfg


def bound(folder):
    cp = c.read(folder/"checkpoint.json")
    y = c.read(folder/"stage.json")
    h = y["stage"]["history"]
    p = folder/(cp["slot"]+".npz")
    if (cp["history"]!=h[:len(cp["history"])] or cp["series"]!=y["stage"]["series"]
            or cp["identity"]!=y["key"] or c.sha(p)!=cp["sha"][1]):
        raise ValueError("DFT snapshot")
    with np.load(p) as raw:
        ports = np.concatenate([raw[c+str(j)] for j in range(4) for c in "EH"])
        # As for bend30's isolated reference, bound both terminal increments on
        # the original four-port norm despite the auxiliary patch monitors.
        limit = r.d.bound(cp["norm"],np.linalg.norm(ports),[v[2] for v in h[len(cp["history"])-1:]])
    if not 0<=limit<=.002:
        raise ValueError(f"Four-port increment bound {limit}")
    return limit


def incident(ref,m):
    from meep.simulation import FluxData
    tag = "" if m<24 else "3"
    with np.load(ref) as a:
        return FluxData(E=a["E"+tag],H=a["H"+tag])


def acquire(m,L):
    mp = c.solver()
    mp.verbosity(0)
    s,mon,folder,key,ref,_ = build(mp,m,L)
    s.load_minus_flux_data(mon[3],incident(ref,m))
    print("Ready",key,flush=True)
    c.save(s,mon,folder,key)
    print(r.stage(folder,key),bound(folder),flush=True)
    s.reset_meep()


if __name__=="__main__":
    if sys.argv[1:]==["forecast"]:
        data = prediction()
        with FORECAST.open("xb") as f:
            f.write(data)
        print(c.sha(FORECAST))
    else:
        acquire(*map(int,sys.argv[1:]))
