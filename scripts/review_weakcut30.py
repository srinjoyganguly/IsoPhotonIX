"""Test light-line signs and aperture sensitivity without choosing a source."""
import gzip
import hashlib
import json
import numpy as np

from scripts import measure_weakcut30 as a
from scripts.measure_weakcut30 import m,s,c,q


def power(x):
    w=np.ones(x.shape[-1])
    w[[0,-1]]=.5
    return np.sum(np.outer(w,w)*(x[0]*x[3].conj()-x[1]*x[2].conj())).real


def observe(r,h,d,ids):
    from check_third_meep_source import joint,external
    from measure_vector_step_meep import CLAD,FREQ
    tags,rows,x=zip(*(a.sample(r,h,d,b) for b in (1,2)))
    ids.extend(tags)
    j=int(10*d)-50
    u=np.array(x)[:,:,j:j+101,j:j+101]
    refs=[[joint(f) for f in external(p,.46,c.T)] for p in (m.EME,s.z.REF)]
    z=abs(np.array(list(map(joint,u))).conj()@np.swapaxes(refs,1,2))
    admitted=[]
    metrics=[]
    for i,(n,t,g) in enumerate(rows):
        match=min(z[:,i,2])
        margin=min(z[:,i,2]-np.maximum(z[:,1-i,2],z[:,i,:2].max(axis=1)))
        metrics.append([n,match,margin])
        if match>=.95 and margin>=.05 and n>np.sqrt(CLAD) and g>0 and abs(t/FREQ-1)<=1e-5:
            admitted.append(i+1)
    repeat=[]
    if d==5 and h!=160:
        old,row=q.source(r,h,460)
        repeat=[abs(rows[0][0]-row["metrics"][0][0]),abs(np.vdot(joint(old),joint(u[0])))]
    return dict(first=metrics[0],second=rows[1][0],bands=admitted,p=power(u[0])/power(x[0]),repeat=repeat)


def review():
    from measure_vector_step_meep import CLAD
    ref=json.loads(gzip.decompress(a.GRID.read_bytes()))["levels"][-1]["checks"][1]["index"]
    out=[]
    ids=[]
    for r in s.R:
        for h in a.H:
            jobs=[observe(r,h,d,ids) for d in a.D]
            y=jobs[0]["repeat"]
            ok=(not y or (y[0]<=1e-6 and y[1]>=.999999)) and all(x["bands"]==[1] for x in jobs)
            u,v=[x["first"][0] for x in jobs[1:]]
            out.append(dict(r=r,h=h,rows=jobs,admission=bool(ok),stable=abs(v-u)<=8e-5,index=abs(v-ref)<=8e-5))
    digest=hashlib.sha256("".join(ids).encode()).hexdigest()
    return dict(plan=m.sha(a.PLAN),worker=m.sha(a.__file__),review=m.sha(__file__),raw=digest,rows=out,
                reference=ref,cladding=np.sqrt(CLAD))


if __name__=="__main__":
    a.bind()
    q.v.archive(review(),m.DOC/"vector-eme-weakcut30.json.gz")
