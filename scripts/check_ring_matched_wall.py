"""Qualify a flat-interface-trained reciprocal wall against exact electrostatics of disks and annuli."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.calibrate_loaded_ring3d import disk_fractions
from scripts.loaded_ring_x_registration import ROOT,digest
from scripts.matched_reciprocal_wall import constrained_links
from scripts.reciprocal_ring_wall import OFFSETS,reciprocal_links
from scripts.ring_wall_tensor import in_plane_inverse

EPS=3.48**2


def polar_solution(ri,ro):
    # Potential in each region is -(A*r+B/r)*cos(theta) for unit x incidence.
    if ri==0:
        a=2/(1+EPS);coeff=np.array([[a,0],[a,0],[1.,ro**2*(1-EPS)/(1+EPS)]])
    else:
        mat=np.array([[1,-1,-1/ri**2,0],[1,-EPS,EPS/ri**2,0],
                      [0,1,1/ro**2,-1/ro**2],[0,EPS,-EPS/ro**2,1/ro**2]])
        ai,am,bm,bo=np.linalg.solve(mat,[0,0,1,1])
        coeff=np.array([[ai,0.],[am,bm],[1.,bo]])
    continuity=[]
    for radius,j in ((ri,0),(ro,1)):
        if not radius:continue
        n=(1,EPS,1)
        e0,b0=coeff[j];e1,b1=coeff[j+1]
        continuity.extend((e0+b0/radius**2-e1-b1/radius**2,
                           n[j]*(e0-b0/radius**2)-n[j+1]*(e1-b1/radius**2)))
    return coeff,max(abs(v) for v in continuity)


def averages(cx,cy,ri,ro,coeff,quad):
    # Partition the x integral wherever a circle meets either horizontal edge.
    # Each vertical segment has exact elementary antiderivatives for both E and D.
    x0,x1=cx-.5,cx+.5;y0,y1=cy-.5,cy+.5
    breaks=[x0,x1]
    for r in (ri,ro):
        if r<=0:continue
        for p in (r,np.sqrt(max(r*r-y0*y0,0)),np.sqrt(max(r*r-y1*y1,0))):
            breaks.extend(v for v in (-p,p) if x0<v<x1)
    breaks=np.unique(breaks)
    t,w=quad;out=np.zeros((2,2,2))
    for a,b in zip(breaks[:-1],breaks[1:],strict=True):
        x=a+(t+1)*(b-a)/2;wx=w*(b-a)/2
        inner=np.sqrt(np.maximum(ri*ri-x*x,0));outer=np.sqrt(np.maximum(ro*ro-x*x,0))
        lines=np.clip(np.stack([np.full_like(x,y0),-outer,-inner,inner,outer,np.full_like(x,y1)]),y0,y1)
        low,high=lines[:-1],lines[1:];mid=(low+high)/2
        r2=x[None,:]**2+mid**2
        reg=np.where(r2>=ro**2,2,np.where(r2<ri**2,0,1))
        aa,bb=coeff[reg,0],coeff[reg,1]
        denom1=high**2+x**2;denom0=low**2+x**2
        dy=(high/np.maximum(denom1,1e-30)-low/np.maximum(denom0,1e-30))*bb
        dx=x*(1/np.maximum(denom1,1e-30)-1/np.maximum(denom0,1e-30))*bb
        bulk=aa*(high-low);values=np.array([[bulk-dy,dx],[dx,bulk+dy]])
        for jj,weight in enumerate((np.ones_like(reg),np.where(reg==1,EPS,1.))):
            out[jj]+=np.einsum("abij,ij,j->ab",values,weight,wx)
    return out


def action(xx,yy,links,dx,dy):
    x=xx*dx;y=yy*dy
    for link,(sx,sy) in zip(links,OFFSETS,strict=True):
        x+=link*np.roll(dy,(-sx,-sy),(0,1))
        y+=np.roll(link*dx,(sx,sy),(0,1))
    return x,y


def evaluate(tag,ri,ro,xc,yc):
    span=int(np.ceil(ro))+4;ix=np.arange(-span,span+1)-xc;iy=np.arange(-span,span+1)-yc
    def geometry(x,y):
        f=disk_fractions(x,y,1.,ro)
        if ri:f-=disk_fractions(x,y,1.,ri)
        f=np.where(f<1e-10,0,np.where(f>1-1e-10,1,f))
        xx,yy=np.meshgrid(x,y,indexing="ij");r=np.hypot(xx,yy)
        return f,np.divide(xx,r,out=np.zeros_like(r),where=r>0),np.divide(yy,r,out=np.zeros_like(r),where=r>0)
    fx,nxx,nyx=geometry(ix+.5,iy);fy,nxy,nyy=geometry(ix,iy+.5)
    xx,xyx,_=in_plane_inverse(fx,nxx,nyx,1,0,EPS,1,1)
    _,xyy,yy=in_plane_inverse(fy,nxy,nyy,1,0,EPS,1,1)
    inv=np.zeros((9,*fx.shape,1))
    for j,v in ((0,xx),(1,xyx),(3,xyy),(4,yy),(8,np.ones_like(yy))):inv[j,:,:,0]=v
    old,_=reciprocal_links(inv,1/EPS,1.);old=old[:,:,:,0]
    new,fit=constrained_links(fx,fy,nxx,nyx,nxy,nyy,xx,yy,old,EPS,1.)
    # The same pair acts across the transpose; the two-by-two energy blocks
    # bound the global operator after summing four 1/4 diagonal contributions.
    bound=0.
    for k,(sx,sy) in enumerate(OFFSETS):
        partner=np.roll(yy,(-sx,-sy),(0,1))
        edge=4*new[k]
        lo=(xx-1/EPS)*(partner-1/EPS)-edge**2
        hi=(1-xx)*(1-partner)-edge**2
        bound=min(bound,float(np.min(lo)),float(np.min(hi)))
    selx=(fx>0)&(fx<1);sely=(fy>0)&(fy<1)
    origx,origy=selx.copy(),sely.copy()
    for sx,sy in OFFSETS:
        selx|=np.roll(origy,(-sx,-sy),(0,1));sely|=np.roll(origx,(sx,sy),(0,1))
    reqx,reqy=selx.copy(),sely.copy()
    for sx,sy in OFFSETS:
        reqx|=np.roll(sely,(sx,sy),(0,1));reqy|=np.roll(selx,(-sx,-sy),(0,1))
    coeff,boundary=polar_solution(ri,ro)
    sampling_error=0.;data={}
    for name,req,x,y,component in (("x",reqx,ix+.5,iy,0),("y",reqy,ix,iy+.5,1)):
        out=np.zeros((2,2,*fx.shape))
        for i,j in zip(*np.nonzero(req),strict=True):
            vals=[]
            for order in (16,32):
                vals.append(averages(x[i],y[j],ri,ro,coeff,QUAD[order])[:,component,:])
            sampling_error=max(sampling_error,float(np.max(abs(vals[0]-vals[1])/np.array([1.,EPS])[:,None])))
            out[:,:,i,j]=vals[-1]
        data[name]=out
    measurements={}
    for direction,idx in (("x",0),("y",1)):
        dx,dy=data["x"][1,idx],data["y"][1,idx]
        true=np.r_[data["x"][0,idx][selx],data["y"][0,idx][sely]]
        normalizer=np.sqrt(np.mean(true**2))
        phi=np.r_[np.arctan2(nyx,nxx)[selx],np.arctan2(nyy,nxy)[sely]]
        methods={}
        for name,links in (("old",old),("new",new)):
            ex,ey=action(xx,yy,links,dx,dy)
            diff=(np.r_[ex[selx],ey[sely]]-true)/normalizer
            methods[name]=dict(rms=float(np.sqrt(np.mean(diff**2))),p95=float(np.percentile(abs(diff),95)),
                geometric_error_harmonic={str(m):float(abs(np.mean(diff*np.exp(-2j*m*phi)))) for m in (23,24,25)},
                error=abs(diff).tolist())
        measurements[direction]=methods
    return dict(shape=tag,inner_radius_cells=ri,outer_radius_cells=ro,center_cells=[xc,yc],
        exact_boundary_residual=boundary,quadrature_normalized_max=sampling_error,minimum_pair_determinant_margin=bound,
        xy_transpose_by_construction=True,normalized_link_fit=fit,measured=measurements)


QUAD={n:np.polynomial.legendre.leggauss(n) for n in (16,32)}


def run(data):
    data.mkdir(parents=True,exist_ok=True);cases=[]
    for tag,ri,ro in (("disk-small",0,5.45),("disk-large",0,9.25),("ring-r20",2.9*20,3.3*20),("ring-r24",2.9*24,3.3*24)):
        for xc,yc in ((0.,0.),(.5,.25)):
            dest=data/f"{tag}-x{xc:g}-y{yc:g}.json"
            if not dest.exists():
                print(dest.name,flush=True)
                row=evaluate(tag,ri,ro,xc,yc)
                dest.write_text(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
            cases.append(json.loads(dest.read_bytes()))
    scores={}
    for direction in ("x","y"):
        scores[direction]={}
        for typ in ("ring","disk"):
            rows=[r["measured"][direction] for r in cases if r["shape"].startswith(typ)]
            a,b=[np.concatenate([r[k]["error"] for r in rows]) for k in ("old","new")]
            gain=1-float(np.linalg.norm(b)/np.linalg.norm(a));ratio=float(np.percentile(b,95)/np.percentile(a,95))
            count=sum(r["new"]["rms"]<=r["old"]["rms"] for r in rows)
            ok=bool(gain>=.1 and ratio<=1.05 and count>=3) if typ=="ring" else gain>=-.05
            scores[direction][typ]=dict(pooled_fractional_RMS_improvement=gain,pooled_p95_ratio=ratio,
                improved_cases=count,cases=len(rows),qualified=ok)
    physics=bool(all(r["exact_boundary_residual"]<=1e-10 and r["quadrature_normalized_max"]<=5e-4 and
                     r["minimum_pair_determinant_margin"]>=-1e-12 for r in cases))
    for r in cases:
        for methods in r["measured"].values():
            for channel in methods.values():channel.pop("error")
    folder=ROOT/"docs/verification"
    return dict(protocol_sha256=digest(folder/"ring-matched-wall-protocol.json"),source_sha256=digest(Path(__file__)),
        constitutive_solver_sha256=digest(ROOT/"scripts/matched_reciprocal_wall.py"),cases=cases,scores=scores,
        physical_checks_pass=physics,admit_full_gpu=bool(physics and all(v["qualified"] for s in scores.values() for v in s.values())),
        scope="Independent static fields and dual-cell integrals of dielectric disks and annuli. A lower electrostatic residual is a model admission test; the actual dynamical ring and commercial optical return must still be measured.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.data),separators=(",",":"),allow_nan=False)+"\n")
