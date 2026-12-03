"""Validate a reciprocal shared-quadrant wall coefficient against exact dielectric jump fields."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh
from scipy.sparse import coo_matrix

from scripts.loaded_ring_x_registration import ROOT, digest
from scripts.reciprocal_ring_wall import OFFSETS, reciprocal_links
from scripts.ring_wall_tensor import in_plane_inverse

LO=1/3.48**2
HI=1.


def fraction(distance, nx, ny, scale):
    """Exact fraction on the low side of a half-plane in an axis-aligned square."""
    a,b=sorted((abs(nx)*scale,abs(ny)*scale))
    t=distance+(a+b)/2
    if a<1e-14:return np.clip(t/b,0,1)
    u=np.clip(t,0,a+b)
    c=(np.maximum(u,0)**2-np.maximum(u-a,0)**2-np.maximum(u-b,0)**2)/(2*a*b)
    return np.where(t<=0,0,np.where(t>=a+b,1,np.clip(c,0,1)))


def clipped_polygon(distance,nx,ny,scale):
    h=scale/2
    points=[(-h,-h),(h,-h),(h,h),(-h,h)]
    polygon=[]
    for a,b in zip(points,points[1:]+points[:1],strict=True):
        da=distance-nx*a[0]-ny*a[1];db=distance-nx*b[0]-ny*b[1]
        if da>=0:polygon.append(a)
        if (da<0<db) or (db<0<da):
            w=da/(da-db);polygon.append((a[0]+w*(b[0]-a[0]),a[1]+w*(b[1]-a[1])))
    if len(polygon)<3:return 0.
    x,y=np.array(polygon).T
    return abs(np.dot(x,np.roll(y,-1))-np.dot(y,np.roll(x,-1)))/(2*scale**2)


def subcapacity(x,y):
    return np.minimum(np.sqrt(np.maximum(x-LO,0)*np.maximum(y-LO,0)),
                      np.sqrt(np.maximum(HI-x,0)*np.maximum(HI-y,0)))


def shared_link(qxx,qxy,qyy,first,second):
    cap=subcapacity(qxx,qyy)
    ratio=np.divide(qxy,cap,out=np.zeros_like(qxy),where=cap>1e-13)
    if np.max(abs(ratio))>1+1e-9:raise ValueError("Shared quadrant exceeds its passive spectral bounds.")
    return np.clip(ratio,-1,1)*subcapacity(first,second)/4


def register(angle,shift):
    nx,ny=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
    indices=np.arange(-7,8)
    x,y=np.meshgrid(indices,indices,indexing="ij")
    def material(px,py,size):
        d=shift-nx*px-ny*py
        return fraction(d,nx,ny,size),d
    fx,_=material(x+.5,y,1.)
    fy,_=material(x,y+.5,1.)
    def operator(f):
        return in_plane_inverse(f,nx,ny,1,0,3.48**2,1,1)
    xx,xyx,_=operator(fx)
    _,xyy,yy=operator(fy)
    inv=np.zeros((9,*x.shape,1));inv[0,:,:,0]=xx;inv[1,:,:,0]=xyx;inv[3,:,:,0]=xyy
    inv[4,:,:,0]=yy;inv[8,:,:,0]=1.
    old,_=reciprocal_links(inv,LO,HI)
    old=old[:,:,:,0]
    new=np.empty_like(old,dtype=float);area_error=0.
    affected_x=(fx>0)&(fx<1);affected_y=(fy>0)&(fy<1)
    for i,(sx,sy) in enumerate(OFFSETS):
        f,dist=material(x+(.5+sx)/2,y+(.5+sy)/2,.5)
        for v in dist[abs(dist)<.6]:
            area_error=max(area_error,abs(clipped_polygon(v,nx,ny,.5)-float(fraction(v,nx,ny,.5))))
        qxx,qxy,qyy=operator(f)
        new[i]=shared_link(qxx,qxy,qyy,xx,np.roll(yy,(-sx,-sy),(0,1)))
        if sx:new[i,-sx:]=0
        if sy:new[i,:,:-sy]=0
        affected_x |= np.roll((fy>0)&(fy<1),(-sx,-sy),(0,1))
        affected_y |= np.roll((fx>0)&(fx<1),(sx,sy),(0,1))
    use=(abs(x)<6)&(abs(y)<6)
    node=np.arange(x.size).reshape(x.shape);n=x.size
    def matrix(links):
        i1=[node.ravel(),node.ravel()+n];i2=i1.copy();data=[xx.ravel(),yy.ravel()]
        for link,(sx,sy) in zip(links,OFFSETS,strict=True):
            j=n+np.roll(node,(-sx,-sy),(0,1));take=link!=0
            i1.extend((node[take],j[take]));i2.extend((j[take],node[take]));data.extend((link[take],link[take]))
        return coo_matrix((np.concatenate(data),(np.concatenate(i1),np.concatenate(i2))),shape=(2*n,2*n)).tocsr()
    mats={k:matrix(z) for k,z in (("old",old),("new",new))}
    reports={}
    for name,m in mats.items():
        h=m.toarray()
        eigenvalues=eigvalsh(h,driver="evd",check_finite=True)
        small,large=eigenvalues[0],eigenvalues[-1]
        a=np.sin(.713*np.arange(2*n));b=np.cos(.441*np.arange(2*n))
        reciprocity=abs(a@(m@b)-b@(m@a))/(np.linalg.norm(a)*np.linalg.norm(b))
        reports[name]=dict(minimum_eigenvalue=float(small),maximum_eigenvalue=float(large),
            max_relative_reciprocity_residual=float(reciprocity),polarizations={})
        for pol,dn,et in (("normal_D",1.,0.),("tangential_E",0.,1.)):
            d=np.r_[(nx*dn-ny*et*(1+fx*(3.48**2-1))).ravel(),
                    (ny*dn+nx*et*(1+fy*(3.48**2-1))).ravel()]
            e=np.r_[(nx*dn*(1+fx*(LO-1))-ny*et).ravel(),
                    (ny*dn*(1+fy*(LO-1))+nx*et).ravel()]
            mask=np.r_[(use&affected_x).ravel(),(use&affected_y).ravel()]
            norm=np.sqrt(np.mean(e[mask]**2))
            errors=abs((m@d-e)[mask])/norm
            reports[name]["polarizations"][pol]=dict(count=len(errors),rms=float(np.sqrt(np.mean(errors**2))),
                p95=float(np.percentile(errors,95)),relative_errors=errors.tolist())
    return dict(angle_deg=angle,shift_cells=shift,area_crosscheck_max=area_error,
        aligned_max_link=float(abs(new).max()) if angle in (0,90) else None,methods=reports)


def run():
    holdout=[register(a,s) for a in (7,17,29,39,51,61,73,83) for s in (-.45,-.2,.05,.3)]
    limits=[register(a,.05) for a in (0,45,90)]
    all_rows=holdout+limits
    # A translation-invariant anisotropic tensor must be recovered on spatially uniform D.
    xx,xy,yy=in_plane_inverse(.37,.8,.6,1,0,3.48**2,1,1)
    same=4*shared_link(np.array(xx),np.array(xy),np.array(yy),np.array(xx),np.array(yy))
    constant=abs(float(same)-xy)
    good_structure=bool(constant<=1e-12 and max(s["area_crosscheck_max"] for s in all_rows)<=1e-10 and
        max(r["aligned_max_link"] for r in limits if r["aligned_max_link"] is not None)<=1e-12 and
        all(v["max_relative_reciprocity_residual"]<=1e-12 and v["minimum_eigenvalue"]>=LO-1e-12 and
            v["maximum_eigenvalue"]<=HI+1e-12 for row in all_rows for v in row["methods"].values()))
    performance={}
    for pol in ("normal_D","tangential_E"):
        both={}
        for how in ("old","new"):
            raw=np.concatenate([r["methods"][how]["polarizations"][pol]["relative_errors"] for r in holdout])
            both[how]=dict(rms=float(np.sqrt(np.mean(raw**2))),p95=float(np.percentile(raw,95)))
        improved=sum(r["methods"]["new"]["polarizations"][pol]["rms"]<r["methods"]["old"]["polarizations"][pol]["rms"] for r in holdout)
        gain=1-both["new"]["rms"]/both["old"]["rms"];p95_ratio=both["new"]["p95"]/both["old"]["p95"]
        performance[pol]=dict(methods=both,fractional_RMS_improvement=gain,p95_ratio=p95_ratio,
            improved_placements=improved,qualified=bool(gain>=.15 and p95_ratio<=1.05 and improved>=24))
    for row in all_rows:
        for m in row["methods"].values():
            for p in m["polarizations"].values():p.pop("relative_errors")
    return dict(protocol_sha256=digest(ROOT/"docs/verification/ring-shared-quadrant-protocol.json"),
        source_sha256=digest(Path(__file__)),homogeneous_constant_xy_error=constant,structural_gates=good_structure,
        holdouts=holdout,limits=limits,holdout_performance=performance,
        admit_full_gpu=bool(good_structure and all(p["qualified"] for p in performance.values())),
        scope="Manufactured static Maxwell E and D discontinuities for independent planar walls. These are field-operator comparisons, not optical ring spectra. Only a prequalified candidate can consume a full-device GPU run.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(run(),separators=(",",":"),allow_nan=False)+"\n")
