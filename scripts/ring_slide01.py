"""One checked lateral placement of a straight tangent to the 3D ring."""
from itertools import product
import json
import os
from pathlib import Path
import resource
import sys

import numpy as np

from scripts import angular01 as registered, ring_between01 as between
from scripts.angular01 import axis as a, check, digest, tilt, slope

PLAN=a.EV/"ring-slide01.md"
CONTROL=a.EV/"ring-between01.json.gz"
CROPS=(1.45,1.65)


def cases():
    for r,i in product((24,28),range(4)):
        yield (r,i,0,1,0,0)
        yield (r,i,0,1,2,0)
        yield (r,i,0,1,2,1)
    for m,i,r,c,h in product((2,6,4,1,3,5,7),range(4),(24,28),range(2),range(3)):
        if (m==4 and i>0) or (m==2 and (c,h)==(0,1)):
            continue
        yield (r,i,c,h,m,0)


def name(case):
    return "-".join(map(str,case))


def slab(r,c,z,diag,phase):
    # The cell centres in p move by the negative of the translation.
    y=1/np.sqrt(1+int(diag))
    x=-y if diag else 0.
    n,m=np.ceil([c*r/y,c*r]).astype(int)
    origin=(3.1*r/y-.5 if diag else -3.6*r)+phase
    p=np.arange(-n,n)-(origin-round(origin))
    f,g,h=[a.area(p+d,r,diag) for d in (-.5*diag,.5,0)]
    def mix(d):
        v=np.arange(-m,m+1)-z+d-.5
        return np.diff(v.clip(-.09*r,.09*r)),np.diff(np.minimum(v,-.09*r))
    s,b=mix(.5)
    ez=h[:,None]/(s/a.SI+b/a.OX+1-s-b)+(1-h[:,None])/(b/a.OX+1-b)
    s,b=mix(0)
    ex=a.in_plane_inverse(f[:,None],x,y,s,b,a.SI,a.OX,1)[0]
    ey=a.in_plane_inverse(g[:,None],x,y,s,b,a.SI,a.OX,1)[2]
    links=np.zeros((4,*ex.shape))
    grad=margin=0.
    if diag:
        for k in np.flatnonzero(s>1e-12):
            links[:,:,k],err,low=a.fit(f,g,x,y,ex[:,k],ey[:,k],s[k],b[k])
            grad,margin=max(grad,err),min(margin,low)
    return np.stack([ex,ey,1/ez]),links,grad,margin


def mask_checks(r):
    errors=[]
    for c,z,kind in product(CROPS,(0,.25,.5),a.BANDS):
        current=slab(r,c,z,kind!="bus",.5 if kind=="shifted" else 0.)
        old=a.material(r,c,z,kind)
        errors.extend(float(abs(k-l).max()) for k,l in zip(current[:2],old[:2],strict=True))
    check(max(errors)<=1.e-10,"axial or diagonal mask")
    return max(errors)


def solve(r,c,z,diag,phase,k0,dt,bracket):
    d,l,gradient,margin=slab(r,c,z,diag,phase)
    target=(2*np.sin(k0*dt/2)/dt)**2
    b=1.93*k0
    previous=None
    trace=[]
    dual=bracket is not None
    for it in range(2 if dual else 7):
        if dual:
            b=k0*(bracket+(-1)**it*1e-6)
        curl,inv=a.operators(b,r,d,l,diag)
        op=inv@curl.getH()@curl if dual else curl@inv@curl.getH()
        if not dual:
            check(abs(op-op.getH()).max()<=1e-10,"Hermitian")
        sigma=target*(.995 if dual else .975)
        lu=a.splu((op-sigma*a.sp.eye(d.size)).tocsc(),permc_spec="MMD_AT_PLUS_A")
        resolvent=a.LinearOperator(op.shape,matvec=lu.solve,dtype=op.dtype)
        fn=a.sp.linalg.eigs if dual else a.eigsh
        w,h=fn(op,1 if dual else 3,sigma=sigma,OPinv=resolvent,ncv=14,tol=1e-10,
               v0=np.random.default_rng(203).normal(size=d.size))
        del resolvent,lu
        if dual:
            check((w[0].real-target)*(-1)**it>0 and
                  np.linalg.norm(op@h[:,0]-target*h[:,0])<1e-5,"electric bracket")
            trace.append(w[0].real-target)
            continue
        u,v,e=(inv@(curl.getH()@h)).reshape((*d.shape,3))
        norm=lambda y:np.sum(abs(y)**2,axis=(0,1))
        mag=norm((np.roll(v,1,0)-u)/np.sqrt(2) if diag else v)
        te=mag/(mag+norm(e))
        t=r*np.sqrt(1+int(diag))
        j,=np.flatnonzero((w>0)&(w<(2*t*np.sin(b/(2*t)))**2/a.OX)&(te>.65))
        field,ev=h[:,j],w[j]
        def ray(q):
            C,M=a.operators(b+q,r,d,l,diag)
            E=C.getH()@field
            return np.vdot(E,M@E).real
        deriv=(ray(.0001)-ray(-.0001))/.0002
        overlap=1. if previous is None else abs(np.vdot(previous,field))
        err=np.linalg.norm(op@field-ev*field)/ev
        check(b/k0>1.4441 and deriv>0 and overlap>.95 and err<=1e-8,"propagating mode")
        trace.append([b/k0,te[j],overlap,deriv,err,ev/target-1])
        if abs(ev/target-1)<=1e-8:
            return dict(index=b/k0,trace=trace,gradient=gradient,margin=margin)
        b-=(ev-target)/deriv
        previous=field
    check(dual,"iteration limit")
    return trace


def registration(data):
    check(digest(PLAN)=="bfaf592ad2e92e30239043d155b8500c24069dfd3b0a6d74c99190464675587e" and
          digest(CONTROL)=="992560b3691a648450e198ca196e5fef2f38884c1099c0d2e3fb7b390865d1c4","protocol")
    return dict(files={p.name:digest(p) for p in (PLAN,CONTROL,Path(__file__),Path(registered.__file__),
                Path(a.__file__),Path(tilt.__file__),Path(slope.__file__),Path(between.__file__))},
                meshes={str(r):dict(registration=registered.registration(data,r),mask=mask_checks(r))
                        for r in (24,28)})


def acquire(home,case):
    r,i,j,h,m,dual=case
    inputs=home/"inputs.json"
    row=json.loads(inputs.read_bytes())
    for p in (PLAN,CONTROL,Path(__file__),Path(registered.__file__),Path(a.__file__),
              Path(tilt.__file__),Path(slope.__file__),Path(between.__file__)):
        check(digest(p)==row["files"][p.name],"solver identity")
    cfg=row["meshes"][str(r)]["registration"]
    bracket=None
    pins=dict(case=case,inputs=digest(inputs))
    if dual:
        earlier=home/(name(case[:-1]+(0,))+".json")
        rec=json.loads(earlier.read_bytes())
        check(rec["pins"]==dict(case=list(case[:-1]) + [0],inputs=digest(inputs)),"primal")
        pins["root"]=digest(earlier)
        bracket=rec["value"]["index"]
    args=r,CROPS[j],h/4
    extra=m/8,cfg["k0"],cfg["dt"],bracket
    if i<2:
        value=solve(*args,bool(i),*extra)
    else:
        value=(tilt if i==2 else slope).solve(*args,*extra)
    if not m:
        known=between.angular.slope.load("ring-angular01")["meshes"][str(r)]
        check(abs(known["quarter_index"][[0,1,3,5][i]][j]-value["index"])<=1e-8,"existing root")
    return dict(pins=pins,value=value)


if __name__=="__main__":
    data,home=map(Path,sys.argv[1:3])
    tag=sys.argv[3]
    check(len(os.sched_getaffinity(0))==1,"one CPU required")
    resource.setrlimit(resource.RLIMIT_AS,(2560*1024**2,)*2)
    result=registration(data) if tag=="inputs" else acquire(home,{name(c):c for c in cases()}[tag])
    with (home/(tag+".json")).open("x") as stream:
        json.dump(result,stream,allow_nan=False,sort_keys=True)
