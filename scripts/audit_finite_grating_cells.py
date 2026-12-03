"""Compare staggered silicon coverage with independent polygon intersections and layer integrals."""
import argparse
import json
from pathlib import Path

import gdstk
import numpy as np

from scripts import calibrate_finite_grating as model
from scripts import lumerical_grating3d
from scripts.qualify_fiber_apertures import PROTOCOL, sha


def audit(r):
    m=model.settings('tidy3d',r,'direct-yee',grating_domain='mirror-y')
    dx=1/r
    h=m['width']/2
    g=m['guide_width']/2
    length=m['taper']
    # Deliberately use vector polygons and a separately defined etch sequence.
    taper=gdstk.Polygon([(-55,-g),(-length,-g),(0,-h),(0,h),(-length,g),(-55,g)])
    residual=gdstk.rectangle((0,-40),(30,40))
    teeth=[gdstk.rectangle((i*m['period'],-h),((i+m['fill'])*m['period'],h)) for i in range(m['teeth'])]
    coords=[(-50.03,g),(-50.,-g),(-49.97,g),(-37.5,(h+3*g)/4),
            (-25.,(h+g)/2),(-.01,h),(.01,h),(.63,-h),(.49,0),(.62,0),
            (2.413,.01),(0,8),(-1.,8),(12.40,1.82)]
    worst=0.;samples=0
    for c in range(3):
        for x,y in coords:
            x-=0 if c==0 else dx/2
            y-=0 if c==1 else dx/2
            cell=gdstk.rectangle((x-dx/2,y-dx/2),(x+dx/2,y+dx/2))
            b,rd=model.straight_silicon_coverage(m,np.array([x]),np.array([y]))
            for polys,target in [([taper,residual],b),([taper,*teeth],rd)]:
                exact=sum(p.area() for p in gdstk.boolean(polys,cell,'and',precision=1e-10))/dx**2
                worst=max(worst,float(abs(exact-target[0,0])));samples+=1
    if worst>1e-7:raise ValueError('Analytical taper/tooth area failed independent GDS clipping.')
    _,_,(_,ys,zs)=model.grid(m)
    axes=(np.array([-52.,0.,.3,13.,1.20]),ys,zs)
    eps=np.full((3,len(axes[0]),len(ys),len(zs)),m['n_oxide']**2)
    lumerical_grating3d.silicon_on_yee_grid(m,axes,eps,model.straight_silicon_coverage)
    mirror=[];thickness=[]
    for c,mat in enumerate(eps):
        diff=mat-mat[:,::-1] if c==1 else mat[:,1:]-mat[:,:0:-1]
        mirror.append(float(np.max(abs(diff))))
        film=m['height']-m['etch']
        # At x=0.3 and x=13 the whole sampled cell lies inside the ridge/residual slab respectively.
        # For x-normal Ex and y-normal Ey use arithmetic depth; reconstruct Ez from series capacitance.
        for ix,depth in ((2,m['height']),(3,film)):
            column=mat[ix,len(ys)//2,:]
            silicon,oxide=m['n_si']**2,m['n_oxide']**2
            weight=(1/column-1/oxide)/(1/silicon-1/oxide) if c==2 else (column-oxide)/(silicon-oxide)
            thickness.append(float(abs(dx*weight.sum()-depth)))
    if max(mirror)>1e-5 or max(thickness)>1e-7:
        raise ValueError(f'Native mirror or integrated etch depth differs: {mirror}, {thickness}')
    return dict(cells_per_um=r, independent_polygon_samples=samples, max_area_fraction_error=worst,
                component_max_mirror_epsilon_error=mirror,max_recovered_thickness_error_um=max(thickness))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=dict(protocol_sha256=sha(PROTOCOL),engine='gdstk',version=gdstk.__version__,
                continuous_geometry='Finite taper and teeth, laterally extended residual film.',cases=[audit(r) for r in (12,16,17,18)])
    with args.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
