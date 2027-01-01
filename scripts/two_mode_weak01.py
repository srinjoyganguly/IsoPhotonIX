"""Conditional six-port replay on the two-coupler CPU benchmark. No calibration."""
import argparse
import gzip
from hashlib import sha256
import io
import json
import os
from pathlib import Path

import numpy as np
from backend.compact_network import PHASE_CONVENTION, solve_circuit
from backend.optical_touchstone import export_touchstone, import_touchstone
from scripts import lorentz_circuit01 as fields

d = fields.d
packet = d.b.r.packet
DOC = fields.PLAN.parent
DATA = Path(__file__).resolve().parents[1]/"docs/verification/two-mode-weak01.json.gz"
PIN = "78ea9ad1d118bfbdb0322806e9fb3ea78ef4d46fb72fa64fa6f591464cb6ab11"
PARENT = "129f4d3f5cbf13c2aee1d22b043990bb4f8f43bb5cdaaa60cdb71ca861136543"
F = 1/1.55 + np.array([-.02, 0., .02])
TAGS = ("power", "raw", "power_zero", "raw_zero", "fundamental", "swapped")
PORTS = ("outerLo", "outerHi", "evenLo", "evenHi", "oddLo", "oddHi")
Q = np.array([[1., -1.], [1., 1.]])/np.sqrt(2)


def records():
    names = ("circuit01", "circuit01-half", "circuit01-mix", "circuit01-lorentz",
             "circuit-bend-opposite", "circuit-bend30")
    paths = [DOC/(k+".json.gz") for k in names]+[DOC/"hierarchy-straight-referenced.json"]
    key = sha256(b"".join(sha256(p.read_bytes()).digest() for p in paths)).hexdigest()
    raw = DATA.read_bytes()
    if key != PARENT or sha256(raw).hexdigest() != PIN:
        raise ValueError("Changed coefficients or references")
    return json.loads(gzip.decompress(raw))


def same(x, y):
    np.testing.assert_allclose(x, y, rtol=0., atol=1e-11, equal_nan=False)


def column(v):
    return np.asarray(v)@[1, 1j]


def transpose(x):
    return x.swapaxes(-1, -2)


def half(v, r, zero=False):
    """Measured upper drive and assumed mirror. Internal coordinates ordered by mode."""
    C = np.stack([v[:, [1,0,3,2]]*[1,1,-1,-1], v], axis=2)
    R = np.stack([r[:, ::-1], r], axis=2)
    A = np.zeros((3,4,4), complex)
    t = C@Q
    D = Q.T@R@Q
    same(D[:,0,1], 0.)
    same((transpose(t).conj()@t)[:,0,1], 0.)
    if not zero:
        peaks = []
        for j in (0,1):
            u, w = t[:,:,j], D[:,j,j]
            norm = np.sum(abs(u)**2, axis=1)
            if np.min(norm) <= 1e-12:
                raise ValueError("Dark parities")
            # Assume an orthogonal completion on the excited direction only.
            A -= (w.conj()/norm)[:,None,None]*u[:,:,None]*u[:,None,:]
            peaks.extend([np.sqrt(abs(w)**2+norm)]*2)
    x = np.block([[R, transpose(C)], [C, A]])
    same(x, transpose(x))
    sv = np.linalg.svd(x, compute_uv=False)
    if not zero:
        same(sv[:,:4], np.sort(np.stack(peaks, axis=1), axis=1)[:,::-1])
        same(sv[:,4:], 0.)
    return x, sv[:,0]


def model(x, sign, m, rates, tag, external):
    ports = []
    for i, name in enumerate(PORTS):
        direction = sign if i < 2 else -sign
        j = int(i >= 4)
        ports.append(dict(name=name, profile_id="isolated"+str(j), center_y_um=1.25 if i%2 else -1.25,
                          reference_plane_um=4.75*direction, outward="+x" if direction>0 else "-x",
                          neff_real=rates[::-1,j].tolist(), neff_imag=[0.]*3))
    data = dict(schema="isophotonix-compact-model", schema_version=1, name="Conditional "+tag,
                wavelength_um=(1/F[::-1]).tolist(), valid_bin=[True]*3, ports=ports,
                basis_id=f"signedLocalEy{m}", normalization="unit-modal-power",
                phase_convention=PHASE_CONVENTION, s_real=x[::-1].real.tolist(), s_imag=x[::-1].imag.tolist(),
                source=dict(kind="analytical", label="Assumed internal response. Diagnostic only.",
                            config_sha256=PIN, implementation_sha256=d.c.sha(Path(__file__))))
    raw, side = export_touchstone(data)
    restored = import_touchstone(raw, json.loads(json.dumps(side)))
    if restored != data:
        raise ValueError("Changed mapping")
    rf = None
    if external:
        import skrf
        stream = io.StringIO(raw.decode("ascii"))
        stream.name = "half.s6p"
        rf = skrf.Network(file=stream)
        np.testing.assert_allclose(rf.f, 299792458e6*F, rtol=2e-15)
        same(rf.s, x)
        same(rf.z0, 1.)
    return restored, rf


def direct(a, b):
    """Eliminate the eight internal beams. Right half first on right incidence."""
    left, right = np.vsplit(np.eye(4), 2)
    out = []
    for r, l in zip(a, b, strict=True):
        drive = np.vstack([r[2:,:2]@right, l[2:,:2]@left])
        lhs = np.block([[np.eye(4), -r[2:,2:]], [-l[2:,2:], np.eye(4)]])
        f, g = np.vsplit(np.linalg.solve(lhs, drive), 2)
        out.append(np.vstack([l[:2,:2]@left+l[:2,2:]@f, r[:2,:2]@right+r[:2,2:]@g]))
    return np.stack(out)


def solve(a, b, m, rates, tag, external):
    ma, right = model(a, 1, m, rates, tag, external)
    mb, left = model(b, -1, m, rates, tag, external)
    swap = int(tag=="swapped")
    ports = [dict(name=k, endpoint=["A" if i>=2 else "B", PORTS[i%2]]) for i,k in enumerate(d.NAMES)]
    result = solve_circuit(dict(schema="isophotonix-circuit", schema_version=1, models={"A":ma,"B":mb},
        instances=[dict(id=k,model=k) for k in ("A","B")], external_ports=ports,
        connections=[dict(a=["A",PORTS[i]], b=["B",PORTS[i^swap]], length_um=0.) for i in range(2,6)]))
    if not all(result["valid_bin"]) or result["external_ports"]!=list(d.NAMES):
        raise ValueError(result["rows"])
    perm = [0,1,3,2,5,4] if swap else list(range(6))
    b = b[:,perm][:,:,perm]
    full = direct(a,b)
    app = (np.asarray(result["s_real"])+1j*np.asarray(result["s_imag"]))[::-1]
    tests = [app,transpose(full)]
    if external:
        import skrf
        left.renumber(perm, list(range(6)))
        same(left.s,b)
        tests.append(skrf.connect(left,2,right,2,num=4).s)
    if tag.endswith("zero"):
        same(full[:,:2,2:], transpose(b[:,2:,:2])@a[:,2:,:2])
    for x in tests:
        same(x, full)
    peak = np.linalg.svd(full, compute_uv=False)[:,0]
    same(peak, [r["maximum_singular_value"] for r in result["rows"][::-1]])
    return full, peak, max(float(np.max(abs(full-x))) for x in tests)


def targets(m):
    h = d.b.old.archived(m, F)[0]
    cases = {"SS":np.stack([h*0,h,h*0,h*0], axis=1)}
    known = packet("circuit01")["rows"]
    for k in ("1","3"):
        cases[k+k] = column(known[f"{m}-{k}"]["s"])
    if m<24:
        cases["22"] = column(packet("circuit-bend-opposite")[str(m)]["s"])
    cases["13"] = column(packet("circuit01-mix")[str(m)]["s"])[:,:4]
    return cases


def evaluate(m, samples, external=False):
    base = packet("circuit01-half")["rows"]
    norm = packet("circuit01-lorentz")["rows"][str(m)]["forecast"]["mirror"]
    if not norm["valid"] or min(norm["ratio"])<.9:
        raise ValueError("Incident control")
    rates = np.asarray(samples["n"])
    refs = targets(m)
    results = {}
    for tag in TAGS:
        blocks = {}
        for k, pair in samples["c"].items():
            v = column(pair)
            if not tag.startswith("raw"):
                v *= np.sqrt(norm["ratio"])[:,None]
            if tag=="fundamental":
                v[:,2:] = 0.
            r = column(base[f"{m}-{k}"]["s"])[:,2:4]
            blocks[k] = half(v, r, tag.endswith("zero"))
        rows = results[tag] = {}
        for case, y in refs.items():
            (a,sa),(b,sb) = [blocks[k] for k in case]
            x, sv, err = solve(a, b, m, rates, tag, external)
            pred = x[:,:,3]
            s, r, p = d.tests(pred,y)
            parity = np.full(6,"p")
            parity[p[2]] = "f"  # parity-major failures to frequency-major mask
            masks = s[0]+r[0]+"".join(parity.reshape(2,3).T.flat)
            masks += "".join("f" if x>1.000001 else "p" for x in np.ravel([sa,sb,sv]))
            if masks!=samples["masks"][tag][case]:
                raise ValueError((m,tag,case,"Changed decision"))
            if m==24 and tag=="power" and case=="13":
                same(pred,column(samples["heldout"]))
            rows[case] = dict(gates=[s[0],r[0],p[2]], singular=np.stack([sa,sb,sv]).tolist(),
                 signed_error=d.c.native.as_pairs(pred-y), replay_error=err,
                 rms=float(np.sqrt(np.mean(abs(pred[:,:2]-y[:,:2])**2))))
            if tag=="raw_zero":
                dagger = transpose(b[:,2:,:2]).conj()@a[:,2:,:2]
                rows[case]["dagger"] = d.r.compare(dagger[:,:,1],y[:,:2])[0]
        # A local odd mode changes sign on swapping the waveguide centres.
        if tag=="raw_zero":
            for case,y in refs.items():
                A,B = [column(samples["c"][k]) for k in case]
                crossed = np.sum(A*B[:,[1,0,3,2]],axis=1)
                rows[case]["wrong_sign"] = d.r.compare(crossed[:,None],y[:,:1])[0]
    return results


def rail(m, path, info):
    """Read one haloed positive-side x=0 plane per diagonal, upper rail at y=1.25."""
    import h5py
    buf = io.BytesIO(gzip.decompress(path.read_bytes()))
    if sha256(buf.getbuffer()).hexdigest()!=info["file"]:
        raise ValueError("Changed parent")
    with h5py.File(buf, "r") as h:
        counts, arr = h["num_chi1inv"][:], h["chi1inv"][:]
    if sha256(arr).hexdigest()!=info["active"]:
        raise ValueError("Changed tensor")
    dims = (22*m-1, 11*m//2-1, 5*m//4+1)
    out = {}
    for (j,k),sl in d.c.parent.w.blocks(counts,len(arr)):
        if sl.stop-sl.start!=np.prod(dims):
            continue
        if (j,k) not in ((0,0),(1,1),(4,2)):
            if np.any(arr[sl]):
                raise ValueError("Nonzero off diagonal")
            continue
        y = 2*np.arange(dims[1])-8*m+2+int(k==1)
        w = 2*np.arange(dims[2])-2+int(k==2)
        out[int(k)] = y,w,arr[sl].reshape(dims)[11*m-1].copy()
    return out


def sample(m, e, ky, beta, omega, weight):
    # Modal unknowns (Ex/i, Ey, Ez) for +x. Construct Hy, Hz for -x.
    a,u,v = [x.reshape(g.shape) for x,g in zip(
        np.split(e,np.cumsum([g.size for g in weight])[:-1]),weight,strict=True)]
    a = np.pad(a,1)
    hy = (ky*v-m*np.diff(a[1:-1],axis=1))/omega
    hz = (m*np.diff(a[:,1:-1],axis=0)-ky*u)/omega

    def avg(g, axis):
        q = [(0,0),(0,0)]
        q[axis] = (1,1)
        g = np.moveaxis(np.pad(g,q),axis,0)
        return np.moveaxis((g[1:]+g[:-1])/2,0,axis)

    axial = np.exp(-1j*beta*np.array([-1,1])[:,None,None]/(2*m))
    rows = []
    # Native layout checked in check_lorentz_circuit01. E carries the weights.
    y = np.arange(-m-1,m+1)
    wy = np.ones(len(y))
    wy[[0,1,-2,-1]] = [.125,.875,.875,.125]
    n = 5*m//4
    slices = [(np.arange(1,n-1),np.ones(n-2),1),
              (np.arange(n-1,n+1),[.875,.125],1),
              (np.arange(-1,1),[.875,.125],0)]
    for E,H,sign in ((avg(v,0),avg(hy,0),-1),(avg(u,1),avg(hz,1),1)):
        for w,wz,reflected in slices:
            iy,iz = np.ix_(y+E.shape[0]//2, w+E.shape[1]//2)
            phase = axial*(sign if reflected else 1)
            electric = E[iy,iz]*phase*np.cos(.5*beta/m)*sign*np.outer(wy,wz)/m**2
            rows.append(np.stack([electric.ravel(),(H[iy,iz]*phase).ravel()]))
    return np.concatenate(rows,axis=1)


def bands(m, f, sec):
    from scipy.sparse.linalg import eigs
    from scripts import beat_bend01 as b
    box, dt = [5,4], .5/m
    omega = 2*np.sin(np.pi*dt*f)/dt
    (y,w), mass = b.lattice(m,box,sec)
    matrix,reconstruct = b.guide.pencil(y,w,np.ones((len(y)-1,len(w)-1)),
                                        2*np.pi/omega,np.concatenate([g.ravel() for g in mass]))
    lam, modes = eigs(matrix.tocsc(),k=12,sigma=(omega*3.475)**2,ncv=40,tol=1e-12,
                      v0=np.random.default_rng(351).standard_normal(matrix.shape[0]))
    ky = np.sqrt(lam)
    beta = 2*m*np.arcsin(ky/(2*m))
    index = beta/(2*np.pi*f)
    err = np.linalg.norm(matrix@modes-modes*lam,axis=0)/(abs(lam)*np.linalg.norm(modes,axis=0))
    solutions = reconstruct(modes,ky)
    selected = {}
    for i in np.argsort(-index.real):
        e = solutions[i]
        r,phi,te,(vertical,even,odd) = b.character(e,ky[i],omega,m,box,mass)
        if not (1.45<index[i].real<3.48 and abs(index[i].imag)<=1e-10 and
                r<=1e-8 and err[i]<=1e-8 and phi>0 and te>=.65 and
                vertical<=.06 and min(even,odd)<=.06):
            continue
        j = int(odd<even)
        if j not in selected:
            selected[j] = index[i].real,sample(m,e,ky[i],beta[i],omega,mass)
    if set(selected)!={0,1}:
        raise ValueError("Missing isolated mode")
    coarse = b.modes(m,[4,3],f,sec)
    wall = [next(row[0] for row in coarse if row[1]==sign) for sign in (1,-1)]
    return tuple(np.stack(x) for x in zip(selected[0],selected[1])) + (wall,)


def validate(m, record):
    """Replay all two-template coefficients and independent input controls from raw fields."""
    from scripts.cross_circuit01 import mirror
    _,ref,path,info,_ = d.b.sources(m)
    sec = rail(m,path,info)
    n, waves, alt = zip(*(bands(m,f,sec) for f in F))
    same(n,record["n"])
    theta = 9.5*2*np.pi*F[:,None]*n
    same(theta-9.5*2*np.pi*F[:,None]*alt,record["wall"])
    W = np.stack(waves,axis=-1)
    ix = fields.permutation(m)
    # Rotate to positive Ey on the positive half-cell, x=-dx/2, z=-dx/2.
    k = len(ix)-4*(2*m+2)+2*(m+1)
    phase = W[:,0,k]*np.exp(-1j*np.pi*F*np.array(n).T/m)
    if np.min(abs(phase))<=1e-10:
        raise ValueError("Unresolved gauge")
    W *= (abs(phase)/phase)[:,None,None,:]
    same(W[:,:,ix],W.conj())
    for j,g in enumerate(W):
        same(mirror(g,m),(-1)**j*g)
    with np.load(ref) as raw:
        inc = fields.field(raw,3 if m>=24 else "")
    flux = d.r.mutual.flux
    denom = fields.reflected(inc,inc[:,ix])
    same(abs(denom/flux(inc)),packet("circuit01-lorentz")["rows"][str(m)]["forecast"]["mirror"]["ratio"])

    def proj(a,g):
        return d.r.mutual.project(a,g)[0]

    def norm(a):
        return np.sqrt((abs(np.asarray(a))**2).sum(axis=(0,2)))

    def power(g):
        return sum(flux(x) for x in g)/flux(inc)

    f = np.sqrt(-1/denom)
    f *= np.where((f*proj(inc,W[0])).real>0,1,-1)
    same(norm([inc-proj(inc,W[0])*W[0]])/norm([inc]),record["incident"])
    shape, fraction = [],[]
    parent = packet("circuit01-half")["rows"]
    for key,v in record["c"].items():
        folder = d.h.ROOT/f"{m}-{key}"
        if (d.measured(m,key)[1]["data"]!=parent[f"{m}-{key}"]["data"]
                or d.c.read(folder/"review.json")["key"]["reference"]!=d.c.sha(ref)):
            raise ValueError("Different half or incident")
        with np.load(folder/"fields.npz") as raw:
            A,B = [[fields.field(raw,j) for j in (i,i+1)] for i in (4,0)]
        coeff = [f*proj(a,g)*np.sqrt(-flux(g)) for g in W for a in A]
        same(np.column_stack(coeff),column(v))
        j = int(key!="S")
        C,D = [np.array([(u+(-1)**j*mirror(u,m))/2 for u in g]) for g in (A,B)]
        cross = sum((a*b[::-1].conj()).sum(axis=(0,1))/2 for a,b in zip(D,C,strict=True))
        same(np.angle(cross/sum(flux(c) for c in C)*np.exp(-1j*theta[:,j])),record["phase"][key])
        if j:
            parts = [np.array([proj(u,W[1])*W[1] for u in g]) for g in (C,D)]
            shape.append([norm(a-b)/norm(a) for a,b in zip((C,D),parts,strict=True)])
            fraction.append([power(b)/power(a) for a,b in zip((C,D),parts,strict=True)])
    same(np.max(shape,axis=(0,3)),record["shape"])
    same([fn(fraction,axis=(0,2)) for fn in (np.min,np.max)],record["fraction"])


def assessment(sample, rows):
    """Keep observed masks separate from unobserved block diagnostics."""
    summary = {}
    for tag, cases in rows.items():
        halves, total, tests = {}, [], []
        for key,row in cases.items():
            a,b,x = row["singular"]
            halves.update(zip(key,(a,b)))
            total.extend(x)
            s,r,p = row["gates"]
            tests.append([s.count("p"),r.count("p"),6-len(p)])
        peak = np.array([np.max(list(halves.values())),max(total)])
        failed = [int(np.sum(np.asarray(q)>1.000001)) for q in (list(halves.values()),total)]
        mix = cases["13"]
        summary[tag] = dict(passed=np.sum(tests,axis=0).tolist(),sigma=peak.tolist(),misses=failed,
                            mixed=mix["gates"][0],rms=mix["rms"])
    phase = np.array([a for k,a in sample["phase"].items() if k!="S"])
    theta = 19*np.pi*F[:,None]*sample["n"]
    alt = [np.angle(np.exp(1j*(phase+theta[:,1]-x))) for x in (theta[:,0],19*np.pi*F*1.45)]
    propagation = [int(np.sum(abs(x)<=.12)) for x in (phase,*alt)]
    main = summary["power"]
    ok = (main["passed"]==[6*len(rows["power"])]*3 and main["misses"]==[0,0]
          and all("f" in summary[k]["mixed"] for k in ("fundamental","swapped"))
          and np.max(sample["incident"])<=.06 and np.max(np.abs(sample["wall"]))<=.12
          and max(np.max(abs(phase)),np.max(np.abs(sample["phase"]["S"])))<=.12)
    return dict(conditional=bool(ok),pure_odd=bool(np.max(sample["shape"])<=.06),
                phase=propagation,network=summary,
                numerical_error=max(r["replay_error"] for x in rows.values() for r in x.values()))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("raw","skrf","details"):
        cli.add_argument("--"+name,action="store_true")
    args = cli.parse_args()
    if args.skrf:
        from importlib.metadata import version
        if version("scikit-rf")!="1.8.0":
            cli.error("Expected scikit-rf 1.8.0")
    if args.raw:
        env = dict(CUDA_VISIBLE_DEVICES="",JAX_PLATFORMS="cpu",OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",MEEP_BACKEND="cpu")
        if len(os.sched_getaffinity(0))!=1 or any(os.getenv(k)!=v for k,v in env.items()):
            cli.error("Use one CPU, one thread and hide CUDA")
    output = {}
    for mesh, data in records().items():
        if args.raw:
            validate(int(mesh),data)
        result = evaluate(int(mesh),data,args.skrf)
        out = output[mesh] = assessment(data,result)
        if args.details:
            out.update(details=result,inputs=data)
    print(json.dumps(output,allow_nan=False,indent=2))
