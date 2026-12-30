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


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bound_reports():
    docs = Path("docs/verification")
    slots = docs/"ring-slots.json.gz"
    assert digest(slots) == "3860cf45aaf14d14da9e03d399af9ecb5932e6942bf3c9df7270a4b02370c332"
    result = read(slots)
    seam = read(docs/"ring-seam.json.gz")
    for prefix, record in (("slots",result), ("seam",seam)):
        assert digest(docs/f"ring-{prefix}-protocol.json") == record["protocol"]
        for key, name in (("script","review"), ("worker","measure")):
            assert digest(Path(f"scripts/{name}_ring_{prefix}.py")) == record[key]
    pins = docs/"ring-slots-pins.json"
    assert digest(pins) == result["preflight"]
    proof = json.loads(pins.read_bytes())
    assert all(proof[k] == result[k] for k in ("protocol","worker"))
    for step, parent in (("slots","seam"),("seam","box")):
        plan = json.loads((docs/f"ring-{step}-protocol.json").read_bytes())
        assert digest(docs/f"ring-{parent}.json.gz") == plan[parent]
    return read(docs/"ring-box.json.gz"), seam, result


def check_cases(result, seam, raw):
    cases = [(m,w) for m in (24,28) for w in (250,500)]
    assert [(r["mesh"],r["width_nm"]) for r in result["rows"]] == cases
    assert result["planes_um"] == seam["offsets_um"] == [i/4 for i in range(-3,4)]
    assert [(s["mesh"],s["role"]) for s in result["stages"]] == [
        (m,f"{leg}-{w}") for m,w in cases for leg in ("west","east","both")]
    assert [s["role"] for s in seam["stages"]] == ["straight","open","lower-only"]*2
    ids = {s["acquisition_id"] for s in seam["stages"]+result["stages"]}
    assert len(ids) == 18 and all(ids)
    assert raw.shape == (4,14,54,17) and np.isfinite(raw).all()


def check_samples(t, crop, reference, expected_crop):
    np.testing.assert_array_equal(crop, expected_crop)
    np.testing.assert_array_equal(t, reference)
    assert t.ndim == 1 and len(t) > 1 and t[1] > t[0] and np.isfinite(t).all()
    np.testing.assert_allclose(np.diff(t), t[1]-t[0], atol=1e-12, rtol=0)


def audit(root):
    if not __debug__:
        raise ValueError("Checks require assertion support")
    box,seam,result=bound_reports()
    assert digest(root/'full.json.gz') == result["full"]
    raw=np.array(read(root/'full.json.gz'),dtype=float)
    check_cases(result,seam,raw)
    count=0
    worst=0
    for a,row in enumerate(result["rows"]):
        m=row['mesh']
        width=row['width_nm']
        case=box['records'][a//2]
        masks=seam['records'][a//2]['status']
        assert case['mesh']==seam['records'][a//2]['mesh']==m
        assert len(masks)==36 and masks[:18]==masks[18:]
        (i,j),(k,l)=case["crop"]
        sources=[root.with_name("ring-seam")/f'r{m}-{label}.npz' for label in ('straight','lower-only')]
        sources += [root / f'r{m}-{s}-{width}.npz' for s in ['west','east','both']]
        records = [seam['stages'][3*(a//2)+i] for i in (0,2)] + result['stages'][3*a:3*a+3]
        chunks=[]
        for f,rec in zip(sources, records, strict=True):
            assert digest(f)==rec["fields_sha256"]
            assert digest(f.with_suffix(".json"))==rec["receipt_sha256"]
            with np.load(f) as ar:
                if not chunks:
                    t=ar['time_um_c']
                check_samples(ar['time_um_c'],ar['crop'],t,case['crop'])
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
                assert np.isfinite(data).all()
                prior=raw[a,6,36*kind+sample]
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
    assert count==48
    print(count,'primary gates',worst,'max absolute error')


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    audit(parser.parse_args().folder)
