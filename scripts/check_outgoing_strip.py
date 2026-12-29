"""Replay the outgoing strip checks with an independent FFT, inertia and E/H sampling."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.reduce_outgoing_strip import review

REPORT=Path("docs/verification/vector-outgoing.json.gz")


def inertia(a):
    """Count signs by symmetric-indefinite factorisation, including 2-by-2 pivots."""
    from scipy.linalg import ldl
    l,d,_=ldl(a)
    np.testing.assert_allclose(l@d@l.T,a,rtol=1e-11,atol=1e-12)
    negative=i=0
    while i<len(d):
        if i+1<len(d) and d[i,i+1]!=0:
            negative+=int(sum(np.linalg.eigvalsh(d[i:i+2,i:i+2])<0))
            i+=2
        else:
            negative+=int(d[i,i]<0)
            i+=1
    return negative


def direct(stage):
    """Use the 20 um periodic 2D multiplier, without the analytic pole integral."""
    receipt=json.loads((stage/"receipt.json").read_bytes())
    r=receipt["config"]["r"]
    with np.load(stage/"fields.npz") as f:
        eps,e=f["eps"],f["E"]
    bg=eps[0,0,0]
    c,y,z=np.where(eps!=bg)
    t=np.sqrt((eps-bg)[c,y,z])
    x=t*e[c,y,z]*np.array([-1j,1,1])[c]
    k0=2*np.pi/1.55
    phase=(np.exp(2j*np.pi*np.fft.fftfreq(20*r))-1)*r
    counts=[]
    for delta in (-1e-6,0.,1e-6):
        b=k0*(receipt["index"][0]+delta)
        d=(b,phase[:,None],phase[None,:])
        denom=b*b-bg*k0*k0+abs(d[1])**2+abs(d[2])**2
        a=np.eye(len(t))
        for i in range(3):
            for j in range(3):
                g=np.fft.ifft2(((i==j)*k0*k0-d[i]*np.conj(d[j])/bg)/denom)
                dy=y[c==i,None]-y[c==j]
                dz=z[c==i,None]-z[c==j]
                block=g[dy,dz]
                np.testing.assert_allclose(block.imag,0.,atol=1e-11)
                a[np.ix_(c==i,c==j)]-=block.real*t[c==i,None]*t[c==j]
        if delta:
            counts.append(inertia(a))
        else:
            error=np.linalg.norm(a@x)/np.linalg.norm(x)
    if not error<1e-11 or counts!=[v["negative"] for v in receipt["endpoints"]]:
        raise ValueError(f"Independent pole check failed for {stage}: {error}, {counts}")
    return error


def samples(path,r):
    from scipy.interpolate import RegularGridInterpolator
    points=np.stack(np.meshgrid(np.arange(-40,41)/40,np.arange(-24,25)/40,indexing="ij"),axis=-1)
    with np.load(path) as f:
        e,h=[f[key].reshape(3,3*r,3*r) for key in ("E","H")]
    y=(np.arange(3*r)-3*r/2)/r
    half=y+.5/r
    return np.stack([RegularGridInterpolator(coords,v)(points) for coords,v in
        (((half,y),e[1]),((y,half),e[2]),((y,half),h[1]),((half,y),h[2]))])


def score(a,b):
    weight=np.ones(a.shape[-2:])
    weight[[0,-1],:]*=.5
    weight[:,[0,-1]]*=.5
    def unit(u):
        x=(u*np.sqrt(weight)).reshape(2,-1)
        return x/np.linalg.norm(x,axis=1)[:,None]
    return abs(np.vdot(unit(a),unit(b)))/2


def independent(root):
    full=review(root)
    public=json.loads(gzip.decompress(REPORT.read_bytes()))
    for key in ("receipts","review","worker","solver","protocol","contour"):
        if full[key]!=public[key]:
            raise ValueError(f"Changed {key}")
    errors,poles=[],[]
    arms=("layer","open")
    ks=(0.,.001)
    grids=(40,56)
    for w in (500,460):
        u={(m,r,k):samples(root/f"{m}-{w}-{r}-{k}"/"fields.npz",r) for m in arms for r in grids for k in ks}
        for r in grids:
            poles.append(direct(root/f"open-{w}-{r}-0.0"))
            for m in arms:
                q=score(*(u[m,r,k] for k in ks))
                errors.append(abs(q-full["cases"][f"{w}-{r}-{m}"]["overlap"]))
            e=[score(*(u[m,r,k] for m in arms)) for k in ks]
            errors.extend(abs(e-np.array(full["tests"][f"{w}-{r}"]["overlap"])))
        for m in arms:
            e=[score(*(u[m,r,k] for r in grids)) for k in ks]
            errors.extend(abs(e-np.array(full["tests"][f"{w}-{m}"]["overlap"])))
    if len(errors)!=24 or not max(errors)<1e-12:
        raise ValueError("Independent E/H checks disagree")
    return dict(maximum_overlap_difference=max(errors),residuals=poles)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    print(independent(parser.parse_args().root))
