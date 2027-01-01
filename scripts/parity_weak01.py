"""Fourier Maxwell residual on native MPB arrays, with and without symmetry."""
import os
import sys
import numpy as np

PLAN = "e8d3b1bd7c86e7410338fbe2653f24864122d7f17bbe3cdc2986f00deb548f7d"


def faraday(e,h,k,f,pitch):
    """E,H are periodic parts, components last. k and f in cycles/µm."""
    n = len(e)
    if (e.shape != (n,n,3) or h.shape != e.shape or not np.isfinite([k,f,pitch]).all()
            or min(n,f,pitch)<=0):
        raise ValueError("Grid")
    E,H = (np.fft.fftn(a,axes=(0,1)) for a in (e,h))
    den = (f*np.linalg.norm(H))**2
    if not den>0 or not np.isfinite(den) or not np.isfinite(E).all():
        raise ValueError("Fields")
    g = np.fft.fftfreq(n,d=pitch)
    out = []
    for sign in ((-1,1) if n%2==0 else (0,)):
        if sign:
            g[n//2] = sign/(2*pitch)
        K = np.empty((n,n,3))
        K[...,0],K[...,1],K[...,2] = k,g[:,None],g[None,:]
        power = np.sum(abs(np.cross(K,E)-f*H)**2,axis=2)
        total = power.sum()
        edge = 0.
        if sign and total:
            j = n//2
            edge = (power[j].sum()+power[:,j].sum()-power[j,j])/total
        out.append([np.sqrt(total/den),edge])
    return out


def acquire(w,n,b):
    """Save native fields as well as the physical comparison grid."""
    m,v = w.m,w.v
    p = w.ROOT/f"parity-{n}-{b}"
    root,raw,meta = [p.with_suffix(x) for x in (".root",".npz",".json")]
    key = dict(worker=m.sha(__file__),plan=PLAN,aux=m.sha(m.DOC/'fold-weak01.json'),n=n,band=b)
    if not meta.exists():
        w.check(not raw.exists(),"partial archive")
        mirror = w.mp.EVEN_Y+w.mp.EVEN_Z if b==1 else 0
        core = w.mp.Block(size=v(w.mp.inf,.46,.22),material=w.mp.Medium(epsilon=w.CORE))
        u = w.mpb.ModeSolver(geometry_lattice=w.mp.Lattice(size=v(0,n/80,n/80)),resolution=80,
            geometry=[core],default_material=w.mp.Medium(epsilon=w.CLAD),
            tolerance=1e-12,deterministic=True,mesh_size=3)
        f = w.FREQ
        if not root.exists():
            k, = u.find_k(mirror,f,b,b,v(1),1e-9,1.47*f,1.42*f,1.53*f)
            m.save(root,dict(key=key,k=k))
        item = m.read(root)
        w.check(item["key"]==key,"root")
        k = item["k"]
        print("root",k/f,flush=True)
        u.num_bands = b+1
        u.k_points = [v(k)]
        u.run_parity(mirror,False)
        eps = u.get_epsilon()
        delta = max(abs(u.get_epsilon_point(p)-d) for p,d in ((v(),w.CORE),(v(0,.75),w.CLAD)))
        native = []
        def sample(i,get):
            field = get(i,False)
            if i==b:
                native.append(np.array(field).squeeze().copy())
            def pair(y,z):
                p = u.get_field_point(v(0,y,z))
                return p.y,p.z
            return np.array([[pair(y,z) for z in w.c.T] for y in w.c.T]).transpose(2,0,1)
        fields = np.array([np.vstack([sample(i,get) for get in (u.get_efield,u.get_hfield)])
                           for i in range(1,b+2)])
        displacement = np.array(u.get_dfield(b,False)).squeeze()
        with raw.open("xb") as out:
            np.savez_compressed(out,native=native,fields=fields,eps=eps,D=displacement)
        m.save(meta,dict(key=key,root=m.sha(root),data=m.sha(raw),delta=delta,
            f=u.freqs[b-1],v=u.compute_group_velocity_component(v(1))[b-1]))
    rec = m.read(meta)
    w.check(rec["key"]==m.read(root)["key"]==key and m.sha(root)==rec["root"]
            and m.sha(raw)==rec["data"],"archive")
    return m.sha(meta),m.read(root)["k"],rec,np.load(raw)


def case(w,n,b):
    old = w.bind(80)
    stamp,k,r,file = acquire(w,n,b)
    with file:
        eps,fields,native = (file[a] for a in ("eps","fields","native"))
    w.check(eps.shape==(n,n) and native.shape==(2,n,n,3) and fields.shape==(b+1,4,101,101),"shape")
    def fill(half):
        return np.diff((np.arange(n+1)-n/2-.5).clip(-half*80,half*80))
    error = abs(eps-w.CLAD-(w.CORE-w.CLAD)*np.outer(fill(.23),fill(.11))).max()
    refs = [[w.joint(f) for f in w.external(p,.46,w.c.T)] for p in (w.m.EME,w.s.z.REF)]
    scores = abs(np.stack(list(map(w.joint,fields))).conj() @ np.swapaxes(refs,1,2))
    others = np.delete(scores[:,:,2],b-1,axis=1)
    rivals = np.maximum(others.max(axis=1),scores[:,b-1,:2].max(axis=1))
    match = min(scores[:,b-1,2])
    margin = min(scores[:,b-1,2]-rivals)
    y,z,h,g = fields[b-1]
    power = np.trapezoid(np.trapezoid((y*g.conj()-z*h.conj()).real,w.c.T),w.c.T)
    index = k/w.FREQ
    repeat = None
    if n==640:
        prev = w.m.read(old.with_suffix(".json"))["n"] if b==1 else w.solve(80,0,0,old)["n"]
        repeat = index-prev
    ok = (error<=1e-8 and r["delta"]<=1e-7 and match>=.95 and margin>=.05 and power>0
          and r["v"]>0 and abs(r["f"]/w.FREQ-1)<=1e-5 and index>np.sqrt(w.CLAD)
          and (repeat is None or abs(repeat)<=1e-8))
    return dict(id=stamp,n=index,f=r["f"],v=r["v"],power=power,match=match,margin=margin,
                repeat=repeat,delta=r["delta"],fill=error,ok=bool(ok),
                residual=faraday(*native,k,r["f"],1/80)),w.joint(fields[b-1])


def review(w):
    pairs = {}
    for n in (640,625):
        for b in (1,3):
            w.check((w.ROOT/f"parity-{n}-{b}.json").exists(),"missing run")
        (a,u),(b,v) = [case(w,n,i) for i in (1,3)]
        shift,match = b["n"]-a["n"],abs(np.vdot(u,v))
        pairs[n] = dict(even=a,full=b,shift=shift,match=match,
                        repeat=bool(abs(shift)<=1e-6 and match>=.999999))
    even,odd = pairs.values()
    def bound(d,t):
        return min(row[0] for row in d[t]["residual"])
    err = bound(even,"even")
    ok = (all(v[t]["ok"] for v in pairs.values() for t in ("even","full"))
          and abs(even["shift"])>1e-6 and odd["repeat"]
          and err>10*bound(even,"full") and max(bound(odd,t) for t in ("even","full"))<err/10
          and all(p>=.9 for _,p in even["even"]["residual"]))
    w.r.b.q.v.archive(dict(plan=PLAN,worker=w.m.sha(__file__),pairs=pairs,edge=bool(ok)),
                      w.m.DOC/"parity-weak01.json.gz")


if __name__=="__main__":
    from scripts import register_weak01 as w
    spec = w.m.DOC/"parity-weak01.json"
    w.check(w.m.sha(spec)==PLAN and w.m.sha(w.__file__)==w.m.read(spec)["worker"]
            and w.PLAN==w.m.read(spec)["registration"],"protocol")
    w.check(len(os.sched_getaffinity(0))==1 and os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU")
    if sys.argv[1:]==["review"]:
        review(w)
    else:
        n,b = map(int,sys.argv[1:])
        w.check(n in (640,625) and b in (1,3),"coordinates")
        row = case(w,n,b)[0]
        print(row)
        w.check(row["ok"],"failed controls")
