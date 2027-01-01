"""Project independent discrete guide predictions on the actual Yee DFT sites."""
import gzip
import json
import sys

import numpy as np
from scripts import flux_weak01 as f
from scripts.map_weak01 import g

PLAN = "e824b7e7fafd17da45459d3431cff48585fae27e3bdb26eefde29274bdf266ce"


def cross(x,y):
    """Integrated tangential product. The aperture has integer-cell edges."""
    def pair(a,b):
        if a.shape!=b.shape or a.shape[0]!=a.shape[1]+1:
            raise ValueError("Yee positions")
        n = a.shape[1]-1
        w = np.r_[.5,np.ones(n-1),.5]
        return np.sum(a[1:-1]*b[1:-1].conj()*w)*(5/n)**2
    return pair(x[0],y[3])-pair(x[1].T,y[2].T)


def split(x,mode):
    e,h = cross(x,mode),cross(mode,x).conj()
    forward,backward = (e+h)/2,(e-h)/2
    rest = [v-(e if i<2 else h)*z for i,(v,z) in enumerate(zip(x,mode,strict=True))]
    flux = cross(x,x).real
    residual = cross(rest,rest).real
    net = abs(forward)**2-abs(backward)**2
    if not abs(flux)>0 or abs((net+residual)/flux-1)>1e-10:
        raise ValueError("Projection balance")
    return forward,backward,flux,residual


def check(mode):
    for a,b in ((1,0),(0,1),(.8+.5j,.2-.1j)):
        x = [(a+(b if i<2 else -b))*v for i,v in enumerate(mode)]
        out = split(x,mode)[:2]
        np.testing.assert_allclose(out,[a,b],atol=1e-10,rtol=0)


def profile(s,r,w,prediction):
    from scipy.interpolate import RegularGridInterpolator
    from check_third_meep_source import joint,external
    p = s.stage(r)/f"phase-{w}-10"
    info,raw = (p.with_suffix(t) for t in (".json",".npz"))
    if s.m.sha(info)!=prediction["id"] or s.m.sha(raw)!=s.m.read(info)["data"]:
        raise ValueError("Discrete mode")
    n = 5*r
    with np.load(raw) as fields:
        ey,ez = np.split(fields["E"],3)[1:]
        hz,mhy = np.split(fields["H"],2)

    node = np.arange(n+1)-n/2
    half = np.arange(n+2)-(n+1)/2
    def sites(a,i):
        x,y = (node,half) if i else (half,node)
        h = a.reshape(n,n)[np.ix_(abs(x).astype(int),abs(y).astype(int))]
        return h*(np.sign(y) if i else np.sign(x)[:,None])
    values = [
        sites(ey,0),sites(ez,1),-sites(mhy,1),sites(hz,0)]
    t = np.arange(-50,51)/20
    grid = tuple(np.meshgrid(t,t,indexing="ij"))
    def sampled(a):
        xy = (half/r,node/r) if a.shape[0]>a.shape[1] else (node/r,half/r)
        return RegularGridInterpolator(xy,a)(grid)
    template = external(s.m.EME,w/1000,t)[2]
    overlap = np.vdot(joint(template),joint(np.stack(list(map(sampled,values)))))
    if not abs(overlap)>=.95:
        raise ValueError("Common gauge")
    for a in values[2:]:
        a *= np.cos(prediction["n"]*g.K/(2*r))
    scale = np.exp(-1j*np.angle(overlap))/np.sqrt(cross(values,values).real)
    basis = [scale*a for a in values]
    check(basis)
    return basis


def samples(s,r,a,b,profiles):
    m = s.m
    root = s.stage(r)/s.tag(a,b)
    ids = []
    runs = []
    for i in range(2):
        marker,raw = [root/f"face-{i}.{x}" for x in ("json","npz")]
        ids.append(m.sha(marker))
        info = m.read(marker)
        if info["data"]!=m.sha(raw) or info["key"]!=m.read(root/"faces.json"):
            raise ValueError("Archived fields")
        row = []
        with np.load(raw) as data:
            for j,w in enumerate((a,b)):
                fields = [data[f"{j}-0-{u}"] for u in range(4)]
                u,v,p,q = split(fields,profiles[w])
                if not p>0:
                    raise ValueError("Nonpositive measured net flux")
                np.testing.assert_allclose(p,f.staggered(fields,(5*r//2,5*r,5*r),0,r),
                                           atol=0,rtol=1e-12)
                row.append([u,v,p,q])
        runs.append(row)
    return np.array(runs),ids


def straight(s,r,w,data,row,ids):
    through = data[:,1,0]/data[:,0,0]
    measured = (np.angle(through)+4*np.pi)/(2.5*g.K)
    t = abs(through)**2
    back = abs(data[:,0,1]/data[:,0,0])
    fraction = 1-data[:,:,3].real/data[:,:,2].real
    drift = abs(through[-1]-through[0])
    native = row["modes"][0]["real_n"]
    err = measured-row["large"]["n"]
    old = s.m.read(s.stage(r)/f"vector-eme-third-meep-straight-{w}-r{r}.json")
    passed = bool(old["physical_purity_gate"] and max(abs(t-1))<=.02 and max(back)<=.02
                  and np.min(fraction)>=.98 and drift<=.005)
    return dict(w=w,ids=ids,n=measured.tolist(),error=err.tolist(),mpb=(measured-native).tolist(),
                legacy=old["measurements"][-1]["n_from_two_propagating_planes"],
                n_ok=bool(max(abs(err))<=8e-5),closer=bool(abs(err[-1])<abs(measured[-1]-native)),
                through=t.tolist(),back=back.tolist(),fraction=fraction.tolist(),drift=drift,
                forward_power=(abs(data[:,:,0])**2).tolist(),
                net=data[:,:,2].real.tolist(),residual=data[:,:,3].real.tolist(),passed=passed)


def step(a,dev,base,ids):
    t = dev[:,1,0]/base[:,0,0]
    r = (dev[:,0,1]-base[:,0,1])/base[:,0,0]
    drift = [abs(z[1]-z[0]) for z in (t,r)]
    return dict(w=a,ids=ids,incident=(abs(base[:,0,0])**2).tolist(),t=np.stack([t.real,t.imag],axis=-1).tolist(),
                r=np.stack([r.real,r.imag],axis=-1).tolist(),T=(abs(t)**2).tolist(),
                net=dev[:,:,2].real.tolist(),residual=dev[:,:,3].real.tolist(),
                drift=drift,late=bool(max(drift)<=.005))


def face(results):
    matrix = np.empty((2,2),complex)
    beta = np.array([p["n"][-1]*g.K for p in results["straight"]])
    phase = np.add.outer(beta,beta)
    for i,a in enumerate(results["step"]):
        matrix[i,i] = complex(*a["r"][-1])
        matrix[1-i,i] = complex(*a["t"][-1])
    return [matrix*np.exp(1j*(distance-1.25)*phase) for distance in (0,20)]


def compare(a,b,mesh):
    out = []
    limits = [.005,.08,.001,.25] if mesh else [.02,.08,.01,.25]
    for i in (0,1):
        x,y = a[1-i,i],b[1-i,i]
        u,v = a[i,i],b[i,i]
        errors = [abs(y)**2-abs(x)**2,np.angle(y/x),abs(v-u),abs(abs(v)/abs(u)-1)]
        out.append(dict(errors=errors,passed=bool(np.all(abs(np.array(errors))<=limits))))
    return out


def study(s,d):
    grid = s.m.DOC/"vector-eme-weakgrid30.json.gz"
    direct = s.m.DOC/"flux-weak01.json.gz"
    baseline = json.loads(gzip.decompress(direct.read_bytes()))
    levels = json.loads(gzip.decompress(grid.read_bytes()))["levels"]
    x,y = levels[-1]["face_common"]
    ref = np.array(x)+1j*np.array(y)
    scans = []
    for r in s.R:
        rows = [row for row in d["rows"] if row["mesh"]==r]
        bases = {w:profile(s,r,w,t["large"]) for w,t in zip(s.W,rows,strict=True)}
        lines,steps,base = [],[],{}
        for t in rows:
            w = t["width"]
            data,ids = samples(s,r,w,w,bases)
            lines.append(straight(s,r,w,data,t,ids))
            base[w] = data
        for a in s.W:
            data,ids = samples(s,r,a,960-a,bases)
            steps.append(step(a,data,base[a],ids))
        scans.append(dict(r=r,straight=lines,step=steps))
    ids = [i for scan in scans for v in scan["straight"]+scan["step"] for i in v["ids"]]
    if ids!=[v["id"] for v in baseline["samples"]]:
        raise ValueError("Drive sequence")
    (a,u),(b,v) = map(face,scans)
    delta = abs(u-v).max()
    return dict(worker=s.m.sha(__file__),plan=PLAN,original=s.m.sha(direct),reference=s.m.sha(grid),
                scans=scans,mesh=compare(a,b,True),reference_tests=[compare(ref,j,False) for j in (a,b)],
                drift_20=delta,stable_20=bool(delta<=.02))


if __name__=="__main__":
    from scripts.review_weaksolid30 import archive
    with f.model.session() as (_,s,_,_):
        m = s.m
        plan = m.DOC/"modal-weak01.json"
        if m.sha(plan)!=PLAN or m.read(plan)["profiles"]!=m.sha(m.DOC/"map-weak01.json.gz"):
            raise ValueError("Protocol")
        d = f.controls(s)
        if sys.argv[1:]==["review"]:
            archive(study(s,d),m.DOC/"modal-weak01.json.gz")
        elif sys.argv[1:]==["profiles"]:
            for row in d["rows"]:
                profile(s,row["mesh"],row["width"],row["large"])
        else:
            r,w = map(int,sys.argv[1:])
            row, = [v for v in d["rows"] if (v["mesh"],v["width"])==(r,w)]
            basis = profile(s,r,w,row["large"])
            data,ids = samples(s,r,w,w,{w:basis})
            print(straight(s,r,w,data,row,ids))
