"""Distinguish transverse absorber bias from missing spatial content of the weak junction."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from backend.vector_eme import _interface
from scripts.outgoing_strip import B, K, contrast, decay, matrix

DOC=Path("docs/verification")
RULE=DOC/"vector-eme-weak-poles-protocol.json"
R=32
RAW=Path("datasets/weak-port-window/eme-r32")


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def pole(width,seed):
    from scipy.optimize import brentq
    chi=contrast(width,R,0.)
    sites=np.nonzero(chi)
    t=np.sqrt(chi[sites])
    def op(n):
        return matrix(n,R,sites,t,64*R)
    n=brentq(lambda x:np.linalg.eigvalsh(op(x))[2],seed-.004,seed+.004,xtol=1e-14)
    lam,q=np.linalg.eigh(op(n))
    checks=[]
    for x in (n-1e-6,n+1e-6):
        m=op(x)
        d,u=np.linalg.eigh(m)
        s=decay(K*K*(x*x-B),R)
        # Alias bound of outgoing_strip.endpoint for 64 um instead of 16.
        bound=len(t)*max(t)**2*(K*K+4*R*R/B)*np.exp(-s*(64*R-np.ptp(sites[2])-1))
        bound/=R*R*np.sinh(s)*(1-np.exp(-64*R*s))
        err=np.linalg.norm(u.T@m@u-np.diag(d))+np.linalg.norm(m-m.T)
        if np.linalg.norm(u.T@u-np.eye(len(t)))>=1 or min(abs(d))<=err+2*bound+1e-10:
            raise ValueError("Unresolved oxide endpoint")
        checks.append([int(sum(d<0)),min(abs(d)),bound,err])
    if [v[0] for v in checks]!=[3,2] or abs(lam[2])>1e-10:
        raise ValueError("Third pole isolation failed")
    j=np.zeros(chi.shape,complex)
    j[sites]=t*q[:,2]*np.array([1j,1,1])[sites[0]]
    return n,j,chi,checks


def reconstruct(n,j,chi,span):
    count=span*R
    mid=slice((span-3)*R//2,(span+3)*R//2)
    curr=np.zeros((3,count,count),complex)
    curr[:,mid,mid]=j
    curr=np.fft.fft2(curr)
    d=R*np.expm1(2j*np.pi*np.fft.fftfreq(count))
    f=(1j*K*n,d[:,None],d[None,:])
    div=sum(np.conj(a)*v for a,v in zip(f,curr))/B
    den=sum(abs(a)**2 for a in f)-K*K*B
    e=np.stack([np.fft.ifft2((K*K*v-a*div)/den) for a,v in zip(f,curr)])
    def curl(v,k):
        x=f[0]*v
        y,z=[R*k*(np.roll(v,-k,i)-v) for i in (1,2)]
        return np.stack([y[2]-z[1],z[0]-x[2],x[1]-y[0]])
    h=curl(e,1)/(1j*K)
    de=B*e
    de[:,mid,mid]+=chi*e[:,mid,mid]
    error=np.linalg.norm(curl(h,-1)+1j*K*de)/(K*np.linalg.norm(de))
    flux=(np.vdot(h[2],e[1])-np.vdot(h[1],e[2])).real/(2*R**2)
    if not flux>0 or (not error<1e-6 and span==32):
        raise ValueError(f"Flux or physical curl {flux}, {error}")
    # Only transverse components enter the interface. Preserve axial quadrature.
    for v in (e,h):
        if np.linalg.norm(v[1:].imag)>1e-10*np.linalg.norm(v):
            raise ValueError("Complex transverse field")
    return dict(E=e/np.sqrt(flux),H=h/np.sqrt(flux),dA=1/R**2),error


def floor(a,b):
    norm=np.linalg.norm
    q=np.linalg.qr(a,mode="reduced")[0]
    v=norm(b-q@(q.conj().T@b),axis=0)
    x,_,rank,_=np.linalg.lstsq(a,b,rcond=1e-11)
    err=max(abs(v-norm(a@x-b,axis=0)))
    if rank!=2 or err>1e-9:
        raise ValueError("Unresolved floor")
    return v,err


def stencil(a,b):
    """Evaluate residuals in independent real-space Laplacian eigenspaces."""
    n=a.shape[1]
    g=np.eye(n)-np.roll(np.eye(n),1,0)
    d,u=np.linalg.eigh(R**2*(g.T@g))
    u=u[:,d<=K*K*B]
    d=d[d<=K*K*B]
    mask=d[:,None]+d<=K*K*B
    # Subtract projected fields before squaring. Subtracting nearly equal
    # energies loses the residual when the drive lies wholly in one band.
    def residual(high):
        def column(v):
            coeff=u.T@v@u
            if high:
                return (v-u@(coeff*mask)@u.T).ravel()
            return coeff[:,mask].ravel()
        x,y=[np.column_stack([column(v[...,i]) for i in range(2)]) for v in (a,b)]
        weights=np.linalg.solve(x.T@x,x.T@y)
        return np.linalg.norm(y-x@weights,axis=0)
    yield residual(True)
    yield residual(False)


def support(a,b,step):
    n=a.shape[-2]
    d=2*R*np.sin(np.pi*np.fft.fftfreq(n))
    inside=d[:,None]**2+d[None,:]**2<=K*K*B
    def spectrum(v):
        return np.fft.fft2(v,axes=(1,2),norm="ortho")
    x,y=map(spectrum,(a,b))
    free,err=floor(a.reshape(-1,2),b.reshape(-1,2))
    both,e=floor(x.reshape(-1,2),y.reshape(-1,2))
    if max(abs(free-both))>1e-9:
        raise ValueError("Parseval disagreement")
    result=dict(guided=free.tolist(),canonical=np.linalg.norm(
        (a@step-b).reshape(-1,2),axis=0).tolist())
    for key,keep in (("add_low",~inside),("add_high",inside)):
        v,diff=floor(x[:,keep].reshape(-1,2),y[:,keep].reshape(-1,2))
        result[key]=v.tolist()
        err=max(diff,err)
    result["floor_error"]=max(err,e)
    delta=max(np.max(abs(v-result[k])) for k,v in zip(("add_low","add_high"),stencil(a,b)))
    if not delta<1e-9:
        raise ValueError("Stencil disagreement")
    result["stencil_error"]=delta
    return result


def interface(fields,ratio):
    fields=[{k:v[k].real for k in "EH"}|dict(dA=v["dA"]) for v in fields]
    l,r=fields
    x=(np.vdot(l["H"][2],r["E"][1])-np.vdot(l["H"][1],r["E"][2]))/(2*R**2)
    s=np.array([[x*x-1,2*x],[2*x,1-x*x]])/(1+x*x)
    np.testing.assert_allclose(s,_interface([l],[r],"reciprocal")[0],atol=1e-10,rtol=0)
    a=np.stack([np.vstack([m["E"][1:]*sign,-m["H"][1:]/ratio])
                for m,sign in zip(fields,(1,-1))],axis=-1)
    # Normalize each excitation by its original drive norm. Both sides are free coefficients.
    b=a.copy()
    b[:2]*=-1
    scale=np.linalg.norm(b.reshape(-1,2),axis=0)
    # Normalize columns independently, transforming S for the canonical residual.
    return s,support(a/scale,b/scale,s*scale[:,None]/scale[None,:])


def sample(v):
    from scripts.measure_matched_third_eme import signed_samples
    # signed_samples takes a 6 um square on the original Yee sites.
    center=v["E"].shape[-1]//2
    crop=slice(center-3*R,center+3*R)
    return signed_samples(v["E"][:,crop,crop],v["H"][:,crop,crop],np.arange(-50,51)/20)


def run():
    import scipy
    from scripts.measure_matched_third_eme import pair
    for path,h in json.loads(RULE.read_bytes())["pins"].items():
        if digest(Path(path))!=h:
            raise ValueError(path)
    src=json.loads((DOC/"vector-eme-matched-third-r32.json").read_bytes())
    meep=json.loads((DOC/"vector-eme-third-meep-step-r32.json").read_bytes())["third_channel"]
    fields=[[],[]]
    for item in src["native_modes"]:
        i,j=item["binding"]["side"],item["binding"]["mode"]
        p=RAW/f"side{i}-mode{j}"/"fields.npz"
        if digest(p)!=item["arrays_sha256"]:
            raise ValueError(str(p))
        with np.load(p) as z:
            g=complex(*item["phase_gauge"])
            fields[i].append(dict(E=g*z["E"],H=g*z["H"],dA=1/R**2,beta=z["beta"]))
    m,res=_interface(*fields,"reciprocal")
    weak=[2,5]
    old=next(p for p in src["measured"] if p["plane_um"]==1.25)
    np.testing.assert_allclose(res,old["continuity"],atol=1e-10,rtol=0)
    ph=np.exp(1.25j*np.array([v["beta"] for side in fields for v in side]))
    np.testing.assert_allclose(m*ph[:,None]*ph, np.array(old["S_re"])+1j*np.array(old["S_im"]),atol=1e-10,rtol=0)
    se,sh=[sum(np.linalg.norm(v[k][1:])**2 for side in fields for v in side)**.5 for k in "EH"]
    poles=[pole(w,src["native_modes"][i]["native_n"][0]) for w,i in zip((500,460),weak)]
    report=dict(protocol=digest(RULE),worker=digest(Path(__file__)),numpy=np.__version__,scipy=scipy.__version__,
                widths_nm=[500,460],poles=[[n,c] for n,_,_,c in poles],
                endpoint_columns=["negative","gap","image_bound","error"],
                planes_um=[-1.25,1.25],windows=[],qualified=False)
    for span in (24,32):
        pair_modes=[]
        gauges=[]
        samples=[]
        for side,(n,j,chi,_) in zip(fields,poles):
            mode,err=reconstruct(n,j,chi,span)
            pair_modes.append(mode)
            c=np.array([np.vdot(sample(q),sample(mode)) for q in side])
            if abs(c[2])<.95 or abs(c[2])-max(abs(c[:2]))<.05:
                raise ValueError(f"Identity lost {c}")
            gauges.append(np.exp(-1j*np.angle(c[2])))
            samples.append([err,*abs(c)])
        s,bounds=interface(pair_modes,sh/se)
        g=np.asarray(gauges)
        p=np.exp(1.25j*K*np.array([u[0] for u in poles]))
        signed=s*(p/g)[:,None]*(p*g)
        ports=[]
        for i,row in enumerate(meep):
            t,r=signed[1-i,i],signed[i,i]
            mt,mr,ot,orr=[complex(*v) for v in (row["Meep_t"],row["Meep_r"],
                        row["matched_r32"]["EME_t"],row["matched_r32"]["EME_r"])]
            ports.append(dict(t=pair(t),r=pair(r),old_shift=[abs(t-ot),abs(r-orr)],
                              flux_excess=abs(t)**2+abs(r)**2-1,dT=abs(t)**2-row["calibrated_modal_T"],
                              phase=np.angle(mt/t),dr=abs(r-mr),relative=abs(abs(mr/r)-1)))
        report["windows"].append(dict(span=span,curl_overlaps=samples,bounds=bounds,ports=ports))
    a,b=report["windows"]
    report["fft_shift"]=max([abs(x-y) for k in ("guided","add_low","add_high")
        for x,y in zip(a["bounds"][k],b["bounds"][k])]+[abs(complex(*x[k])-complex(*y[k]))
        for x,y in zip(a["ports"],b["ports"]) for k in ("r","t")])
    report["sampling_sensitive"]=bool(report["fft_shift"]>.001)
    return report


if __name__=="__main__":
    out=DOC/"vector-eme-weak-poles.json.gz"
    result=json.dumps(run(),allow_nan=False,separators=(",",":")).encode()
    print(result.decode())
    if out.exists():
        if gzip.decompress(out.read_bytes())!=result:
            raise ValueError("Replay mismatch")
    else:
        with out.open("xb") as stream:
            stream.write(gzip.compress(result,mtime=0))
