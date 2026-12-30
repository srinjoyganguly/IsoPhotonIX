"""Check signed flux and interaction via Hermitian Gram matrices at the withheld west plane."""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import math
import numpy as np


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def audit(root):
    if not __debug__:
        raise ValueError("Checks require assertion support")
    docs=Path('docs/verification')
    box=read(docs/'ring-box.json.gz')
    seam=read(docs/'ring-seam.json.gz')
    raw=read(root/'full.json.gz')
    result=read(docs/'ring-slots.json.gz')
    assert hashlib.sha256((root/'full.json.gz').read_bytes()).hexdigest()==result["full"]
    count=0
    worst=0
    for a,row in enumerate(result["rows"]):
        m=row['mesh']
        width=row['width_nm']
        case=box['records'][a//2]
        masks=seam['records'][a//2]['status']
        assert case['mesh']==m
        (i,j),(k,l)=case["crop"]
        sources=[root.with_name("ring-seam")/f'r{m}-{label}.npz' for label in ('straight','lower-only')]
        sources += [root / f'r{m}-{s}-{width}.npz' for s in ['west','east','both']]
        records = [seam['stages'][3*(a//2)+i] for i in (0,2)] + result['stages'][3*a:3*a+3]
        for path,rec in zip(sources, records, strict=True):
            with path.open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest()==rec["fields_sha256"]
        chunks=[]
        for f in sources:
            with np.load(f) as ar:
                t=ar['time_um_c']
                chunks.append(ar['cuts'][:,3,:,i:j,k:l].astype(float).reshape(len(t),4,-1).copy())
        arr=np.stack(chunks[1:])-chunks[0]
        del chunks
        dt=t[1]-t[0]
        for kind in [0,1]:
            decisions=[]
            for sample,flag in enumerate(masks[:18] if kind else masks):
                if flag=='-':continue
                h,d=box['windows'][sample%18]
                idx=np.where(abs(t-case['centre_um_c']-d)<h)[0]
                v=np.abs((t[idx]-case['centre_um_c']-d)/h)
                w=.5+.5*np.cos((np.maximum(v,.65)-.65)*np.pi/.35)
                if kind:
                    post=arr[:,idx]*(math.sqrt(dt)*w)[None,:,None,None]
                    vectors=post.transpose(2,0,1,3).reshape(4,4,-1)
                else:
                    lam=box['wave_um'][sample//18]
                    phase=w*dt*np.exp(2j*math.pi*t[idx]/lam)/complex(*case['incident_ri'][sample//18])
                    vectors=np.einsum('itcu,t->ciu',arr[:,idx],phase,optimize=True)
                # Gram matrices of absolute E and H pairs and the normal component of E x H*.
                eu,ev,hu,hv=vectors
                e=(eu@eu.conj().T+ev@ev.conj().T).real
                b=(hu@hu.conj().T+hv@hv.conj().T).real
                flux=((eu@hv.conj().T-ev@hu.conj().T).real/m**2)*(1 if kind else .5)
                s,west,east,both=np.eye(4)
                add=west+east-s
                def norm(x,f):
                    return math.sqrt(((x@e@x)/(f@e@f)+(x@b@x)/(f@b@f))*.5)
                def compare(y,f):
                    ky,kf=y@flux@y,f@flux@f
                    return [(kf-ky)/abs(kf),norm(y-f,f),ky,kf]
                data=np.array([v for y,f in [(west,s),(east,s),(both,s),(add,both)] for v in compare(y,f)]+
                                                                        [norm(both-add,s)/norm(both-s,s)])
                prior=np.array(raw[a][6][36*kind+sample])
                np.testing.assert_allclose(data,prior,atol=5e-10,rtol=1e-8)
                worst=max(worst,float(np.max(abs(data-prior))))
                decisions.append(data)
                count+=1
            arr2=np.asarray(decisions)
            n=len(arr2)
            passed=(abs(arr2[:,:16].reshape(n,4,4)[:,:,:2])<=[.05,.15]).all(2)
            composite=passed[:,3]&(arr2[:,16]<=.1)
            decisive=composite&~passed[:,2]
            ratio=arr2[:,1]/arr2[:,5]
            r=[n,0,*passed.sum(0),composite.sum(),decisive.sum(),(decisive&(ratio>2)).sum(),(decisive&(ratio<.5)).sum()]
            assert list(map(int,r))==row['counts'][6][0][kind][:10]
            print(m,width,"pulse" if kind else "spectral",n,"west:east",ratio.min(),ratio.max(),"interaction",*np.percentile(arr2[:,16],[0,100]),"pass",passed.sum(0),"decisive",sum(decisive))
    print(count,'primary gates',worst,'max absolute error')


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    audit(parser.parse_args().folder)
