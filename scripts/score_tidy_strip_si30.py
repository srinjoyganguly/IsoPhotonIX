"""Match both SDK modes before scoring real index, loss and transmitted power."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts import tidy_strip_si30 as sdk
from scripts import strip_si30 as native
from scripts.score_strip_si30 import rate, relative, score, read_cases


def match(fields,ref):
    scores=np.array([[native.balanced(v,w) for w in fields] for v in ref])
    ix=scores.argmax(axis=1)
    margin=scores.max(axis=1)-scores.min(axis=1)
    return ix,scores.max(axis=1),margin


def study(nm,srcs,base,data):
    metrics={}
    def test(name,value,limit):
        if not np.isfinite(value):
            raise ValueError(name)
        if name not in metrics or value>metrics[name][0]:
            metrics[name]=[float(value),bool(value<=limit)]
    def overlaps(a,b):
        test("deficit",max(1-native.balanced(u,v) for u,v in zip(a,b,strict=True)),.05)

    ids={}
    obs={}
    for (src,r,i),(idx,eh) in srcs.items():
        g={80:1,100:2}[r]
        pair=[data[nm,q,src,g][2][i] for q in native.SECTORS]
        ix,sim,gap=match(eh,pair)
        test("duplicate",int(ix[0]==ix[1]),0)
        test("deficit",max(1-sim),.05)
        test("ambiguity",max(1-gap),.8)
        ids[src,r,i]=ix.tolist()
        obs[src,r,i]=(idx[ix],eh[ix])
        if i==0:
            test("lossless",max(abs(idx.imag))*4000*np.pi/nm,1e-10)
    for (s,r,i),(_,v) in obs.items():
        for key in ((s,r,0),(s,100,i),('S',r,i)):
            overlaps(v,obs[key][1])
    matched=all(metrics[k][1] for k in ("deficit","duplicate","ambiguity"))
    powers=[]
    if matched:
        def claims(s,r):
            return np.array([obs[s,r,i][0] for i in range(4)]).T
        def losses(x):
            return (x[:,1:]-x[:,:1]).imag*4000*np.pi/nm
        for r in (80,100):
            pred=[]
            for s in 'SJ':
                x=claims(s,r)
                a=losses(x)
                g={80:1,100:2}[r]
                rows=[data[nm,q,s,g][1] for q in native.SECTORS]
                test('nonpositive',int(np.min(a)<=0),0)
                test('index',relative([[m['neff'] for m in row] for row in rows],x.real),.005)
                test('rate',relative([rate(row) for row in rows],a),.05)
                if r==80:
                    y=claims(s,100)
                    test('index_mesh',relative(x.real,y.real),.005)
                    test('loss_mesh',relative(a,losses(y)),.03)
                pred.append(np.exp(-10*a))
            s,j=pred
            powers.append(np.column_stack((s[:,1]-j[:,1],s.min(axis=1)-j.max(axis=1))).tolist())
    eligible=all(base[f'{nm}-{q}']['eligible'] for q in native.SECTORS) and all(x[1] for x in metrics.values())
    return dict(indices=list(ids.values()),worst_and_pass=metrics,matched=matched,eligible=eligible,
                raw_delta_if_matched=powers,qualified_split=bool(np.min(powers)>.02) if eligible else None)


def review(raw,ref):
    seal=json.loads(sdk.PLAN.read_bytes())
    path=native.RULE.with_name("strip-si30.json.gz")
    if (native.sha(sdk.PLAN)!=sdk.PIN or native.sha(path)!=seal["native_report_sha256"]
        or native.sha(native.__file__)!=seal['native_worker']):
        raise ValueError('Native pins')
    base=score(ref)
    original=json.loads(gzip.decompress(path.read_bytes()))
    # At a56b123 the scoring code also allowed acquisition on incomplete inputs.
    # Compare every measurement and verdict after adding a read-only loader.
    if (original["review"]!="75436d763eaebeeef1f59ac04eed1b441b57efa5cb0fe045fab8581c9faa68e9"
        or dict(original,review=base['review'])!=base):
        raise ValueError('Stale native control')
    data=read_cases(ref)
    groups={810:{},830:{}}
    receipts=[]
    sizes={}
    for nm,src,n,ks in native.inputs():
        for r in (80,100):
            for i,k in enumerate(ks):
                label=f'{nm}-{src}-{r}-{i}'
                rec=raw/(label+'.json')
                fields=raw/(label+'.npy')
                row=json.loads(rec.read_bytes())
                if (row['spec']!=dict(source=native.sha(sdk.__file__),plan=sdk.PIN,version='2.11.2',
                                     r=r,nm=nm,src=src,n=n,k=k) or native.sha(fields)!=row['fields']):
                    raise ValueError('Changed two-mode checkpoint')
                files=np.load(fields,allow_pickle=False)
                arr=np.array([complex(*z) for z in row['neff']])
                if files.shape!=(2,4,81,49) or arr.shape!=(2,) or not np.isfinite(arr).all():
                    raise ValueError('Incomplete mode pair')
                desc=[row[key] for key in ('shape','layers','areas')]
                if sizes.setdefault(r,desc)!=desc:
                    raise ValueError('Changed grid')
                groups[nm][src,r,i]=(arr,files)
                receipts.append(native.sha(rec))
    return dict(code=native.sha(__file__),plan=sdk.PIN,worker=native.sha(sdk.__file__),
                native_review=base['review'],
                sizes=sizes,receipts=receipts,
                results={nm:study(nm,arms,base['results'],data) for nm,arms in groups.items()})


if __name__=='__main__':
    out=review(*map(Path,sys.argv[1:3]))
    native.save(Path(sys.argv[3]),out)
    for nm,row in out['results'].items():
        print(nm,row['matched'],row['eligible'],row['worst_and_pass'])
