"""Nested x/z material representations of an eight-period local Tidy3D slab coupon."""
from itertools import product
import numpy as np

DX=.025
WAVES=np.array([1.5,1.525,1.55,1.575,1.60])
PROTOCOL='docs/verification/grating-xz-sampling-protocol.json'
# Named controls select physical state, x/z averaging widths in fine cells, grouping offsets and boundary margin.
CASES={
    'native':('pattern',1,1,0,0,0),'coarse-x':('pattern',2,1,0,0,0),
    'coarse-z':('pattern',1,2,0,0,0),'coarse-xz':('pattern',2,2,0,0,0),
    'shift-x':('pattern',2,1,1,0,0),'shift-z':('pattern',1,2,0,1,0),
    'native-wide':('pattern',1,1,0,0,.5),'ridge-wide':('ridge',1,1,0,0,.5),
}
for flat,(z_bin,z_shift) in product(('ridge','film'),((1,0),(2,0),(2,1))):
    CASES[f'{flat}-z{z_bin}s{z_shift}']=(flat,1,z_bin,0,z_shift,0)


def settings(case,scale=1):
    if case not in CASES or scale not in (1,2):raise ValueError('Outside the registered coupon experiment.')
    state,xb,zb,xs,zs,margin=CASES[case]
    origin=(-3.-margin,-.1,-3.5-margin)
    upper=(8.+margin,.1,2.5+margin)
    shape=tuple(round((u-o)/DX) for o,u in zip(origin,upper))
    return dict(case=case,state=state,x_group=xb,z_group=zb,x_shift=xs,z_shift=zs,margin_um=margin,
                dx_um=DX,origin_um=origin,shape=shape,pml_cells=30,period_um=.620,fill=.8,teeth=8,
                ridge_um=.26,film_um=.10,oxide_cap_top_um=.68,box_bottom_um=-2,
                n_si=3.47,n_oxide=1.44,duration_um_c=180.*scale,source_switch_end_um_c=12/.14)


def group_planes(count,origin,shift_yee,bin_cells,offset):
    indices=np.arange(count)
    starts=offset+(indices-offset)//bin_cells*bin_cells
    return origin+(starts+shift_yee+.5*(bin_cells-1))*DX,DX*bin_cells


def cover(nodes,width,lo,hi):
    return np.clip((np.minimum(nodes+width/2,hi)-np.maximum(nodes-width/2,lo))/width,0,1)


def component_section(g,component,return_silicon=False):
    nx,_,nz=g['shape'];ox,_,oz=g['origin_um']
    x,wx=group_planes(nx,ox,.5 if component==0 else 0,g['x_group'],g['x_shift'])
    z,wz=group_planes(nz,oz,.5 if component==2 else 0,g['z_group'],g['z_shift'])
    fine_z=oz+(np.arange(nz)+(.5 if component==2 else 0))*DX
    oxide=cover(fine_z,DX,g['box_bottom_um'],g['oxide_cap_top_um'])
    handle=cover(fine_z,DX,-np.inf,g['box_bottom_um'])
    background=1+oxide*(g['n_oxide']**2-1)+handle*(g['n_si']**2-1)
    high=cover(z,wz,0,g['ridge_um'])
    low=cover(z,wz,0,g['film_um'])
    if g['state']=='ridge':ridges=np.ones(nx)
    elif g['state']=='film':ridges=np.zeros(nx)
    else:
        ridges=cover(x,wx,-np.inf,0)
        for j in range(g['teeth']):
            start=j*g['period_um']
            ridges+=cover(x,wx,start,start+g['period_um']*g['fill'])
    si=low[None,:]+ridges[:,None]*(high-low)[None,:]
    if si.min()<-1e-11 or si.max()>1+1e-11:raise ValueError('Invalid Si mixture.')
    if return_silicon:return si
    return background[None,:]+si*(g['n_si']**2-g['n_oxide']**2)


def inverse(g):
    sections=np.stack([1/component_section(g,i) for i in range(3)]).astype(np.float32)
    return np.broadcast_to(sections[:,:,None,:],(3,*g['shape'])).copy()


def planes(g):
    ox,_,oz=g['origin_um'];ny=g['shape'][1]
    ix=lambda x:round((x-ox)/DX)
    iz=lambda z:round((z-oz)/DX)
    left,right=ix(-1),ix(6)
    lo,hi=iz(-2.5),iz(1.25)
    ap0,ap1=iz(-1.25),iz(1.25)
    return {'source':((ix(-1.5),0,ap0),(1,ny,ap1-ap0)),
            'left':((left,0,lo),(1,ny,hi-lo+1)),'right':((right,0,lo),(1,ny,hi-lo+1)),
            'bottom':((left,0,lo),(right-left+1,ny,1)),'top':((left,0,hi),(right-left+1,ny,1)),
            'mode_local_z':(ap0-lo,ap1-lo),
            'actual_contour_um':{'x':[ox+left*DX,ox+right*DX],
                                 'z':[oz+(lo+.5)*DX,oz+(hi+.5)*DX]},
            'aperture_sample_z_um':(oz+(np.arange(ap0,ap1)+.5)*DX).tolist()}


def flat_cases(g):
    if g['margin_um']:return 'ridge-wide','film-z1s0'
    suffix=f'-z{g["z_group"]}s{g["z_shift"]}'
    return 'ridge'+suffix,'film'+suffix
