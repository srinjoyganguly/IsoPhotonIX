"""Reflection-invariant spectral test for a single weak even-even mode."""
import gzip
import json
import numpy as np
from numpy.linalg import norm


def fourier(u,inv=False):
    return (np.fft.ifftn if inv else np.fft.fftn)(u,axes=(0,1),norm="ortho")


def normal(u):
    return u/norm(u)


def mirror(u):
    j = (-np.arange(len(u)))%len(u)
    y = (u+u[j]*[-1,1,-1])/2
    return (y+y[:,j]*[-1,-1,1])/2


def setup(n,L,k,material):
    """H is in Fourier coordinates. Material acts on the real-space grid."""
    g = np.fft.fftfreq(n)*n/L
    Q = np.empty((n,n,3))
    Q[...,0],Q[...,1],Q[...,2] = k,g[:,None],g[None,:]
    square = np.sum(Q*Q,axis=2,keepdims=True)
    j = (n+1)//2
    bad = [j,n-j]

    def keep(x):
        x[bad] = 0
        x[:,bad] = 0
        return x

    def project(x):
        h = mirror(x)
        return keep(h-Q*(np.sum(Q*h,axis=2,keepdims=True)/square))

    def apply(h,fields=False):
        a = material(fourier(np.cross(Q,h),True))
        y = -np.cross(Q,fourier(a))
        return (y,a) if fields else keep(y)
    return project,apply,keep,square


def minimise(op,h,trace):
    """One active eigenvector and two local search directions."""
    project,apply,_,square = op
    h = normal(project(h))
    ah = apply(h)
    basis = [(h,ah)]
    for it in range(401):
        value = np.vdot(h,ah).real
        residual = ah-value*h
        err = norm(residual)/value
        if err<=1e-8 or it==400:
            trace.append([it,err])
            return h
        z = project(residual/square)
        for u,_ in basis:
            z -= np.vdot(u,z)*u
        z = normal(z)
        basis.append((z,apply(z)))
        G = np.array([[np.vdot(a,d) for _,d in basis] for a,_ in basis])
        c = np.linalg.eigh((G+G.T.conj())/2)[1][:,0]
        def combine(i):
            return sum(b[i]*v for b,v in zip(basis[1:],c[1:]))
        p,ap = combine(0),combine(1)
        h,ah = c[0]*h+p,c[0]*ah+ap
        s = norm(h)
        h,ah = h/s,ah/s
        a = np.vdot(h,p)
        p,ap = p-a*h,ap-a*ah
        s = norm(p)
        basis = [(h,ah),(p/s,ap/s)]
    raise ValueError("Unreachable")


def evaluate(op,h):
    _,apply,keep,_ = op
    y,a = apply(h,True)
    value = np.vdot(h,y).real
    err = y/value-h
    retained = keep(err.copy())
    E,H = -a/np.sqrt(value),fourier(h,True)
    p = np.sum(E[:,:,1]*H[:,:,2].conj()-E[:,:,2]*H[:,:,1].conj()).real
    return E,H,np.sqrt(value),p,norm(retained),norm(err-retained)

PLAN = "40b2e5873ee8dcf99e97ebb85a6ce006f0677a640234afcb2be01a88e810c8e8"


def tensor(w,n,eps):
    """Use the native inverse tensor at partial pixels, not its scalar trace."""
    v = w.v
    core = w.mp.Block(size=v(w.mp.inf,.46,.22),material=w.mp.Medium(epsilon=w.CORE))
    u = w.mpb.ModeSolver(geometry_lattice=w.mp.Lattice(size=v(0,n/80,n/80)),resolution=80,
            geometry=[core],default_material=w.mp.Medium(epsilon=w.CLAD),num_bands=1,mesh_size=3)
    u.init_params(0,False)
    np.testing.assert_array_equal(eps,u.get_epsilon())
    ij = np.where((eps>w.CLAD+1e-8)&(eps<w.CORE-1e-8))
    T = np.array([u.get_epsilon_inverse_tensor_point(
        v(0,(i-n/2)/80,(j-n/2)/80)).__array__() for i,j in zip(*ij)])
    mat = np.eye(3)/eps[...,None,None]
    mat[ij] = T.real
    defects = [abs(T.imag).max(),abs(T-T.conj().swapaxes(1,2)).max()]
    for axis,sign in enumerate((np.array([1,-1,1]),np.array([1,1,-1]))):
        other = np.take(mat,(-np.arange(n))%n,axis=axis)
        defects.append(abs(mat-other*sign*sign[:,None]).max())

    def apply(x):
        y = x/eps[...,None]
        y[ij] = np.einsum("nij,nj->ni",T,x[ij])
        return y
    return apply,defects


def compare(w,n,E,H,old):
    from scipy.ndimage import map_coordinates
    mesh = np.array(np.meshgrid(*(2*[n/2+w.c.T*80]),indexing="ij"))
    fields = np.array([map_coordinates(a[:,:,j],mesh,order=1) for a in (E,H) for j in (1,2)])
    joint = w.joint(fields)
    refs = [[w.joint(x) for x in w.external(p,.46,w.c.T)] for p in (w.m.EME,w.s.z.REF)]
    z = abs(np.array(refs).conj() @ joint)
    target = min(z[:,2])
    margin = min(z[:,2]-z[:,:2].max(axis=1))
    return joint,target,margin,abs(np.vdot(joint,w.joint(old)))


def run(w,p,n,b,new):
    m = w.m
    stem = w.ROOT/f"project-{n}-{b}"
    fold = m.DOC/"fold-weak01.json.gz"
    # The first acquisition completed, but json.dumps rejected a NumPy
    # boolean in the comparison summary. Retain its exact worker identity.
    original = "b9357b2746484ac58da8d0fe71e994631e521321f1e82ce46a04df03fb7f5a45"
    first = stem.with_name(stem.name+"-0.json")
    legacy = first.exists() and m.read(first)["key"]["worker"]==original
    worker = original if legacy else m.sha(__file__)
    key = dict(worker=worker,plan=PLAN,parent=m.sha(fold),n=n,b=b)
    ref = m.DOC/"parity-weak01.json.gz"
    report = json.loads(gzip.decompress(fold.read_bytes()))
    expected = json.loads(gzip.decompress(ref.read_bytes()))["pairs"][str(n)]["even" if b==1 else "full"]
    w.check(report["prior"]==m.sha(ref) and m.sha(w.ROOT/f"parity-{n}-{b}.json")==expected["id"],"inputs")
    row,k,_,file = p.acquire(w,n,b)
    key["id"] = row
    with file:
        E,H = file["native"]
        D = file["D"]
        old = file["fields"][b-1]
        material,defect = tensor(w,n,file["eps"])
    defect.append(norm(material(D)-E)/norm(E))
    print("Tensor",defect,flush=True)
    w.check(max(defect)<=1e-8,"tensor")
    seed = fourier(H)
    del E,H,D
    trace = []
    for j in range(5):
        before = k
        out,raw = [stem.with_name(stem.name+f"-{j}{s}") for s in (".json",".npz")]
        op = setup(n,n/80,k,material)
        if not out.exists() and new:
            w.check(not legacy,"legacy acquisition is read-only")
            steps = []
            h = minimise(op,seed,steps)
            with raw.open("xb") as f:
                np.savez_compressed(f,h=h)
            m.save(out,dict(key=key,j=j,k=k,steps=steps,data=m.sha(raw)))
        item = m.read(out)
        w.check(item["key"]==key and item["j"]==j and item["k"]==k and item["data"]==m.sha(raw),"state")
        with np.load(raw) as f:
            seed = f["h"]
        E,H,f,power,err,discarded = evaluate(op,seed)
        def energy(q):
            apply = setup(n,n/80,q,material)[1]
            return np.vdot(seed,apply(seed)).real
        step = 1e-5
        velocity = (energy(k+step)-energy(k-step))/(4*f*step)
        w.check(abs(power-velocity)<=1e-8,"power vs group slope")
        trace.append([before/w.FREQ,*item["steps"][0],f/w.FREQ-1,err,discarded])
        print(trace[-1],flush=True)
        if abs(f/w.FREQ-1)<=1e-9 or not (velocity>0 and err<=1e-7):
            break
        k -= (f-w.FREQ)/velocity
        w.check(1.42<k/w.FREQ<1.53,"Newton step outside bracket")
    joint,match,margin,source = compare(w,n,E,H,old)
    index = before/w.FREQ
    ok = (power>0 and velocity>0 and err<=1e-7 and abs(f/w.FREQ-1)<=1e-9
          and index>np.sqrt(w.CLAD) and match>=.95 and margin>=.05)
    return dict(id=m.sha(out),acquisition=worker,n=index,v=velocity,power=power,trace=trace,defect=defect,
                match=match,margin=margin,source=source,ok=bool(ok)),joint


if __name__=="__main__":
    import sys,os
    from scripts import parity_weak01 as p,register_weak01 as w
    m = w.m
    plan = m.DOC/"project-weak01.json"
    def load(name):
        return json.loads(gzip.decompress((m.DOC/name).read_bytes()))
    fold = load("fold-weak01.json.gz")
    w.check(m.sha(plan)==PLAN and fold["plan"]==m.read(plan)["source"] and fold["supported"],"trigger")
    w.check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and len(os.sched_getaffinity(0))==1,"CPU")
    w.bind(80)
    if sys.argv[1:]==["review"]:
        pairs = []
        ref = load("vector-eme-weakcut30.json.gz")["reference"]
        for n in (640,625):
            (a,u),(d,v) = [run(w,p,n,b,False) for b in (1,3)]
            match,delta = abs(np.vdot(u,v)),d["n"]-a["n"]
            errors = [t["n"]-ref for t in (a,d)]
            ok = bool(a["ok"] and d["ok"] and match>=.999999 and abs(delta)<=1e-6)
            pairs.append(dict(n=n,even=a,full=d,delta=delta,match=match,consistent=ok,
                              errors=errors,reference=bool(max(map(abs,errors))<=8e-5)))
        w.r.b.q.v.archive(dict(pairs=pairs,plan=PLAN,worker=m.sha(__file__)),
                          m.DOC/"project-weak01.json.gz")
    else:
        n,b = map(int,sys.argv[1:])
        w.check(n in (640,625) and b in (1,3),"coordinates")
        print(run(w,p,n,b,True)[0])
