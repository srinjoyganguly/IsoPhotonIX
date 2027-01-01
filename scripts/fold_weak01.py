"""Reconstruct the transverse harmonics from H and D, then test both curls."""
import gzip
import json
import numpy as np

PLAN = "bfce9483f570ee3ef3dde1e88f070746f40f05b08334e3918b29410bc37cbfaa"


def assess(e,h,d,k,f,L):
    n = len(e)
    if (not all(x.shape==(n,n,3) for x in (e,h,d)) or min(L,f)<=0
            or not np.isfinite([k,f,L]).all()):
        raise ValueError("Fourier grid")
    E,H,D = (np.fft.fftn(x,axes=(0,1)) for x in (e,h,d))
    if any(not np.isfinite(a).all() or np.linalg.norm(a)==0 for a in (E,H,D)):
        raise ValueError("Non-finite or empty fields")

    c = (n+1)//2
    j = np.arange(n)
    native = np.where(j<=c,j,j-n)
    edge = (j==c)|(j==n-c)
    # H* × (Q × H) = Q |H|² for transverse H and real Q.
    energy = np.sum(abs(H)**2,axis=-1)
    recovered = -f*L*np.cross(H.conj(),D).real
    checks = []
    for d in (1,2):
        axis = 2-d
        den = energy.sum(axis=axis)
        mask = den>1e-14*energy.sum()
        if not mask[c]:
            raise ValueError("Unresolved edge")
        obs = recovered[...,d].sum(axis=axis)
        checks.append([int(mask.sum()),obs[c]/den[c],max(abs(obs[mask]/den[mask]-native[mask]))])

    def curls(g):
        Q = np.empty((n,n,3))
        Q[...,0],Q[...,1],Q[...,2] = k,g[:,None]/L,g[None,:]/L
        diff = np.cross(Q,E)/f-H
        z = np.sum(abs(diff)**2,axis=-1)
        fraction = z[edge[:,None]|edge[None,:]].sum()/z.sum() if z.sum() else 0.
        return dict(faraday=np.linalg.norm(diff)/np.linalg.norm(H),edge=fraction,
                    ampere=np.linalg.norm(np.cross(Q,H)/f+D)/np.linalg.norm(D))
    return dict(axes=checks,standard=curls(np.fft.fftfreq(n)*n),native=curls(native))


def evidence(even,full):
    q = full["native"]
    r = even["native"]
    frequencies = max(row[-1] for row in full["axes"])<=1e-5
    ok = frequencies and q["ampere"]<=1e-6 and full["standard"]["faraday"]>10*q["faraday"]
    return bool(ok and r["faraday"]>10*q["faraday"] and r["edge"]>=.9)


def review():
    from scripts import parity_weak01 as p,register_weak01 as w
    m = w.m
    plan = m.DOC/"fold-weak01.json"
    prior = m.DOC/"parity-weak01.json.gz"
    report = json.loads(gzip.decompress(prior.read_bytes()))
    w.check(m.sha(plan)==PLAN and m.read(plan)["parent"]==p.PLAN==report["plan"]
            and report["worker"]==m.sha(p.__file__),"study")
    pairs = []
    for n in (640,625):
        rows = []
        for i,b in enumerate((1,3)):
            expected = report["pairs"][str(n)][("even","full")[i]]
            marker = w.ROOT/f"parity-{n}-{b}.json"
            w.check(m.sha(marker)==expected["id"],"changed arrays")
            _,k,r,data = p.acquire(w,n,b)
            with data:
                row = assess(*data["native"],data["D"],k,r["f"],n/80)
            np.testing.assert_allclose(row["standard"]["faraday"],expected["residual"][0][0],
                                       rtol=1e-10,atol=1e-14)
            rows.append(row)
        pairs.append(dict(n=n,even=rows[0],full=rows[1],supported=evidence(*rows)))
    w.r.b.q.v.archive(dict(plan=PLAN,prior=m.sha(prior),worker=m.sha(__file__),pairs=pairs,
                          supported=all(v["supported"] for v in pairs)),m.DOC/"fold-weak01.json.gz")


if __name__=="__main__":
    review()
